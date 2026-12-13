/**
 * @file xrt_kernel.h
 * @brief XRT-native launch of a TAPA kernel from an .xclbin, with device
 *        buffers bound to each argument's HBM bank.
 *
 * The TAPA path (`tapa::invoke`) re-programs the device and copies every
 * buffer on every call. For deployment the DF wrappers instead keep the
 * hardware layout of persistent data (memory indices) in HBM buffers that are
 * written once per MemoryIndex version, and move only queries and results per
 * call. Kernel arguments follow the TAPA signature, with each `mmaps<T, N>`
 * expanded to N consecutive pointer arguments.
 */
#ifndef HETEROLLM_LIBRARY_FPGA_XRT_KERNEL_H_
#define HETEROLLM_LIBRARY_FPGA_XRT_KERNEL_H_

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <cstdlib>
#include <memory>
#include <vector>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <ap_int.h>
#include <gflags/gflags.h>
#include <tapa.h>

#include "heterollm/device.h"

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <experimental/xrt_xclbin.h>
#include <experimental/xrt_ip.h>

namespace heterollm {
namespace fpga {

/// True for bitstreams launched through XRT (".xclbin"); ".xo" (cosim) and
/// "" (csim) go through TAPA.
inline bool is_xclbin(const std::string& path) {
    return path.size() > 7 && path.compare(path.size() - 7, 7, ".xclbin") == 0;
}

inline bool is_xo(const std::string& path) { return path.size() > 3 && path.compare(path.size() - 3, 3, ".xo") == 0; }

/// Kernel launch overhead added to co-simulated kernel time (HETEROLLM_COSIM_LAUNCH_US,
/// default the U55C profile's 15 us).
inline double cosim_launch_us() {
    const char* v = std::getenv("HETEROLLM_COSIM_LAUNCH_US");
    return v ? std::atof(v) : 15.0;
}

/// Simulated time at the bitstream's achieved kernel clock: the co-simulation
/// testbench clocks the kernel at 250 MHz (4 ns); HETEROLLM_COSIM_KERNEL_MHZ is
/// the clock the implemented design closed at (unset: 250).
inline double cosim_clock_scale() {
    const char* v = std::getenv("HETEROLLM_COSIM_KERNEL_MHZ");
    const double mhz = v ? std::atof(v) : 0.0;
    return mhz > 0 ? 250.0 / mhz : 1.0;
}

/// Channel buffers of packed words viewed in place as kernel lines (the packed
/// layout is the kernel's line layout), so simulation needs no per-call copy.
template <typename Line, uint64_t C, typename Raw>
tapa::read_only_mmaps<Line, C> line_views(Raw& raw) {
    std::array<Line*, C> ptr{};
    std::array<uint64_t, C> n{};
    for (uint64_t c = 0; c < C; ++c) {
        using Word = std::remove_reference_t<decltype(raw[c][0])>;
        static_assert(sizeof(Line) % sizeof(Word) == 0, "kernel line must be whole words");
        ptr[c] = reinterpret_cast<Line*>(raw[c].data());
        n[c] = raw[c].size() * sizeof(Word) / sizeof(Line);
    }
    return tapa::read_only_mmaps<Line, C>(ptr, n);
}

// The in-place views rely on HLS integer vectors being packed native words.
static_assert(sizeof(tapa::vec_t<ap_uint<32>, 16>) == 64, "packed 32-bit lines");
static_assert(sizeof(tapa::vec_t<ap_int<16>, 16>) == 32, "packed 16-bit half lines");
static_assert(sizeof(tapa::vec_t<ap_int<16>, 32>) == 64, "packed 16-bit lines");

/// Simulated time (ns) at which the co-simulation finished, from the xsim logs
/// under `dir` ("$finish called at time : <t> <unit>"); < 0 if not found.
inline double xosim_finish_ns(const std::string& dir) {
    static const std::regex re(R"(\$finish called at time\s*:\s*([0-9.]+)\s*(fs|ps|ns|us|ms))");
    double best = -1.0;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(dir, ec);
         !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file() || it->path().extension() != ".log") continue;
        std::ifstream in(it->path());
        std::string line;
        while (std::getline(in, line)) {
            std::smatch m;
            if (!std::regex_search(line, m, re)) continue;
            const double v = std::stod(m[1]);
            const std::string u = m[2];
            const double scale = u == "fs" ? 1e-6 : u == "ps" ? 1e-3 : u == "ns" ? 1.0 : u == "us" ? 1e3 : 1e6;
            best = std::max(best, v * scale);
        }
    }
    return best;
}

/// Key of a co-simulated call: its scalar arguments and the contents of its input
/// buffers (read-only and read-write mmaps; write-only ones are outputs).
namespace cosim_key {
struct Hash {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    void word(uint64_t w) {
        h = (h ^ w) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    }
    void bytes(const void* p, size_t n) {
        const auto* c = static_cast<const unsigned char*>(p);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w;
            std::memcpy(&w, c + i, 8);
            word(w);
        }
        uint64_t t = 0;
        std::memcpy(&t, c + i, n - i);
        word(t ^ (static_cast<uint64_t>(n) << 56));
    }
};
struct any_rank {};
struct exact_rank : any_rank {};
template <typename T>
void mix_(Hash&, const T&, any_rank) {}  // anything else (outputs, placeholders) is not part of the key
template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
void mix_(Hash& h, const T& v, exact_rank) { h.bytes(&v, sizeof(v)); }
template <int W> void mix_(Hash& h, const ap_int<W>& v, exact_rank) { const auto t = v.to_string(16); h.bytes(t.data(), t.size()); }
template <int W> void mix_(Hash& h, const ap_uint<W>& v, exact_rank) { const auto t = v.to_string(16); h.bytes(t.data(), t.size()); }
template <typename T> void mix_(Hash& h, const tapa::read_only_mmap<T>& m, exact_rank) { h.bytes(m.get(), m.size() * sizeof(T)); }
template <typename T> void mix_(Hash& h, const tapa::read_write_mmap<T>& m, exact_rank) { h.bytes(m.get(), m.size() * sizeof(T)); }
template <typename M, uint64_t S> void mix_channels_(Hash& h, M c) {  // mmaps index only when non-const
    for (uint64_t i = 0; i < S; ++i) h.bytes(c[static_cast<int>(i)].get(), c[static_cast<int>(i)].size() * sizeof(*c[0].get()));
}
template <typename T, uint64_t S> void mix_(Hash& h, const tapa::read_only_mmaps<T, S>& m, exact_rank) {
    mix_channels_<tapa::read_only_mmaps<T, S>, S>(h, m);
}
template <typename T, uint64_t S> void mix_(Hash& h, const tapa::read_write_mmaps<T, S>& m, exact_rank) {
    mix_channels_<tapa::read_write_mmaps<T, S>, S>(h, m);
}
template <typename T> void mix(Hash& h, const T& v) { mix_(h, v, exact_rank{}); }

/// Output buffers of a call (write-only and read-write mmaps), saved after its RTL
/// simulation and restored for a repeat of the call.
using Outputs = std::vector<std::string>;
template <typename T> void save_(Outputs&, const T&, any_rank) {}
template <typename T> void load_(const Outputs&, size_t&, const T&, any_rank) {}
template <typename M> void save_mmap_(Outputs& o, const M& m) {
    o.emplace_back(reinterpret_cast<const char*>(m.get()), m.size() * sizeof(*m.get()));
}
template <typename M> void load_mmap_(const Outputs& o, size_t& i, const M& m) {
    std::memcpy(m.get(), o.at(i).data(), o.at(i).size());
    ++i;
}
template <typename T> void save_(Outputs& o, const tapa::write_only_mmap<T>& m, exact_rank) { save_mmap_(o, m); }
template <typename T> void save_(Outputs& o, const tapa::read_write_mmap<T>& m, exact_rank) { save_mmap_(o, m); }
template <typename T> void load_(const Outputs& o, size_t& i, const tapa::write_only_mmap<T>& m, exact_rank) { load_mmap_(o, i, m); }
template <typename T> void load_(const Outputs& o, size_t& i, const tapa::read_write_mmap<T>& m, exact_rank) { load_mmap_(o, i, m); }
template <typename M, uint64_t S> void save_channels_(Outputs& o, M c) {
    for (uint64_t k = 0; k < S; ++k) save_mmap_(o, c[static_cast<int>(k)]);
}
template <typename M, uint64_t S> void load_channels_(const Outputs& o, size_t& i, M c) {
    for (uint64_t k = 0; k < S; ++k) load_mmap_(o, i, c[static_cast<int>(k)]);
}
template <typename T, uint64_t S> void save_(Outputs& o, const tapa::write_only_mmaps<T, S>& m, exact_rank) {
    save_channels_<tapa::write_only_mmaps<T, S>, S>(o, m);
}
template <typename T, uint64_t S> void save_(Outputs& o, const tapa::read_write_mmaps<T, S>& m, exact_rank) {
    save_channels_<tapa::read_write_mmaps<T, S>, S>(o, m);
}
template <typename T, uint64_t S> void load_(const Outputs& o, size_t& i, const tapa::write_only_mmaps<T, S>& m, exact_rank) {
    load_channels_<tapa::write_only_mmaps<T, S>, S>(o, i, m);
}
template <typename T, uint64_t S> void load_(const Outputs& o, size_t& i, const tapa::read_write_mmaps<T, S>& m, exact_rank) {
    load_channels_<tapa::read_write_mmaps<T, S>, S>(o, i, m);
}
template <typename T> void save(Outputs& o, const T& v) { save_(o, v, exact_rank{}); }
template <typename T> void load(const Outputs& o, size_t& i, const T& v) { load_(o, i, v, exact_rank{}); }
}  // namespace cosim_key

/// tapa::invoke that, for an RTL co-simulation (".xo"), reports the simulated
/// kernel time (from the xsim log) plus the launch overhead to SimClock in
/// place of the simulation's wall time (see heterollm::SimClock). The xsim work
/// directory is kept when HETEROLLM_KEEP_XOSIM is set. A call whose key (bitstream,
/// scalars, input buffer contents) was simulated before gets that simulation's outputs
/// and simulated time without simulating again (HETEROLLM_COSIM_NO_CACHE: always
/// simulate), so profiles take warm medians over repeats for one RTL simulation per input.
template <typename F, typename... Args>
int64_t timed_invoke(F&& f, const std::string& bitstream, Args&&... args) {
    if (!is_xo(bitstream)) {
        if (!bitstream.empty() || !std::getenv("HETEROLLM_CSIM_HOST_ONLY"))
            return tapa::invoke(std::forward<F>(f), bitstream, std::forward<Args>(args)...);
        // Software simulation with HETEROLLM_CSIM_HOST_ONLY: the stage time is the
        // wrapper's host work alone (warm), the kernel's simulation counts as zero.
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t ns = tapa::invoke(std::forward<F>(f), bitstream, std::forward<Args>(args)...);
        SimClock::add(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(), 0.0);
        return ns;
    }
    // Everything from here on (work-directory setup, simulation, log parsing,
    // cleanup) is cosim bookkeeping, replaced by the simulated kernel time.
    const auto t0 = std::chrono::steady_clock::now();
    struct Simulated {
        double us;                    // kernel time at the achieved clock
        cosim_key::Outputs outputs;  // the call's output buffers
    };
    static std::map<std::pair<std::string, uint64_t>, Simulated> simulated;  // per call key
    const bool cache = !std::getenv("HETEROLLM_COSIM_NO_CACHE");
    std::pair<std::string, uint64_t> key{bitstream, 0};
    if (cache) {
        cosim_key::Hash h;
        (cosim_key::mix(h, args), ...);
        key.second = h.h;
        const auto it = simulated.find(key);
        if (it != simulated.end()) {
            size_t i = 0;
            (cosim_key::load(it->second.outputs, i, args), ...);
            const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            SimClock::add(wall, it->second.us + cosim_launch_us());
            return static_cast<int64_t>(it->second.us * 1e3);
        }
    }
    static int run = 0;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("hl_xosim_" + std::to_string(::getpid()) + "_" + std::to_string(run++));
    gflags::SetCommandLineOption("xosim_work_dir", dir.c_str());
    // An .xo without HLS reports (e.g. RapidStream's output) names no part: HETEROLLM_XOSIM_PART.
    if (const char* part = std::getenv("HETEROLLM_XOSIM_PART")) gflags::SetCommandLineOption("xosim_part_num", part);
    const int64_t ns = tapa::invoke(std::forward<F>(f), bitstream, std::forward<Args>(args)...);
    const double sim_ns = xosim_finish_ns(dir.string());
    if (!std::getenv("HETEROLLM_KEEP_XOSIM")) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (std::getenv("HETEROLLM_COSIM_VERBOSE"))
        std::fprintf(stderr, "timed_invoke: bookkeeping and simulation %.1f us, simulated %.3f us (x %.3f for the kernel clock)\n",
                     wall, sim_ns * 1e-3, cosim_clock_scale());
    if (sim_ns < 0)  // the simulator died (e.g. out of memory): no latency to report
        throw std::runtime_error("RTL co-simulation of " + bitstream + " did not finish (no $finish in the xsim logs)");
    if (cache) {
        Simulated& e = simulated[key];
        e.us = sim_ns * 1e-3 * cosim_clock_scale();
        e.outputs.clear();
        (cosim_key::save(e.outputs, args), ...);
    }
    SimClock::add(wall, sim_ns * 1e-3 * cosim_clock_scale() + cosim_launch_us());
    return ns;
}

/// Wall time per phase of a wrapper's board path, printed per call to stderr when
/// HETEROLLM_XRT_VERBOSE is set (e.g. "lserve: pack 0.1 setup 0.0 query 9.8 run 21.3 ids 8.7 us").
class XrtPhases {
public:
    explicit XrtPhases(const char* name)
        : name_(name), on_(std::getenv("HETEROLLM_XRT_VERBOSE") != nullptr), t_(std::chrono::steady_clock::now()) {}
    void mark(const char* phase) {
        if (!on_) return;
        const auto t = std::chrono::steady_clock::now();
        text_ += std::string(" ") + phase + " " + std::to_string(std::chrono::duration<double, std::micro>(t - t_).count());
        t_ = t;
    }
    ~XrtPhases() {
        if (on_) std::fprintf(stderr, "%s:%s us\n", name_, text_.c_str());
    }

private:
    const char* name_;
    bool on_;
    std::chrono::steady_clock::time_point t_;
    std::string text_;
};

/// Waits for a started run: blocking (XRT's completion wait) or, with HETEROLLM_XRT_SPIN,
/// polling its state, which avoids the interrupt wake-up of the blocking wait.
inline void finish_run(xrt::run& run) {
    static const bool spin = std::getenv("HETEROLLM_XRT_SPIN") != nullptr;
    if (!spin) {
        run.wait();
        return;
    }
    for (;;) {
        const ert_cmd_state st = run.state();
        if (st == ERT_CMD_STATE_COMPLETED) return;
        if (st == ERT_CMD_STATE_ERROR || st == ERT_CMD_STATE_ABORT || st == ERT_CMD_STATE_TIMEOUT)
            throw std::runtime_error("FPGA kernel run failed (ert state " + std::to_string(static_cast<int>(st)) + ")");
    }
}

/// The XRT device the wrappers use (HETEROLLM_XRT_DEVICE, default 0) with `xclbin` loaded.
xrt::device& loaded_device(const std::string& xclbin);

/// Whether p2p buffer objects are worth using on `device`: the shell's P2P BAR covers the
/// card's memory (sysfs p2p_enable). With P2P disabled (U55C: a 256 MB BAR) XRT still maps p2p
/// buffers for the host, but the GPU cannot register them and host access through the BAR is
/// slower than DMA for per-call data. HETEROLLM_P2P=0 turns them off, =force on.
bool p2p_usable(xrt::device& device);

/// bo.sync for per-call transfers (at most 1 MB) on a worker thread that busy-waits for work
/// for HETEROLLM_XRT_DMA_SPIN_MS (default 20) after its last transfer, then sleeps; larger ones,
/// or all with HETEROLLM_XRT_DMA_THREAD=0, in the caller. A small DMA waits ~14 us for its
/// completion interrupt; a thread that slept before it (through a GPU stage) leaves its core in
/// a deep idle state, and each transfer then takes ~21-24 us (c02, measured with
/// build/onboard/bar_bench.cpp); the worker's core only idles for the transfers themselves.
void dma_sync(xrt::bo& bo, xclBOSyncDirection dir, size_t n, size_t offset);

/// Host access to FPGA HBM through a PCIe BAR mapping (p2p buffer objects) is write-combining:
/// stores may wait in the CPU's combining buffers, and loads may be speculated. bar_written()
/// after host stores makes them land in HBM before anything the host does next (a fence drains
/// the combining buffers; a load through the mapping, non-posted, completes only after the
/// posted stores ahead of it); bar_fence() before host loads keeps them after earlier loads
/// (e.g. the poll that saw ap_done).
inline void bar_fence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void bar_written(const void* last_byte) {
    bar_fence();
    const auto a = reinterpret_cast<uintptr_t>(last_byte) & ~uintptr_t(3);
    (void)*reinterpret_cast<const volatile uint32_t*>(a);
}

class XrtKernel {
public:
    /// Device (HETEROLLM_XRT_DEVICE, default 0) and kernel, programmed once per (xclbin, kernel).
    /// The compute unit is driven through its control registers (xrt::ip: arguments, ap_start,
    /// polled ap_done) unless HETEROLLM_XRT_DIRECT=0 or that fails; on the U55C with XRT 2.14
    /// the scheduler's start-to-completion round trip costs ~55 us per call.
    static std::shared_ptr<XrtKernel> get(const std::string& xclbin, const std::string& kernel_name);

    /// Buffer in the HBM bank connected to kernel argument `arg`, poisoned (every byte 0xff: ids
    /// -1, floats NaN) when at most 1 MB or HETEROLLM_XRT_POISON=1: HBM keeps its contents across
    /// runs and processes, so a kernel that never writes an output would otherwise return what
    /// an earlier run with the same inputs left at the same address.
    xrt::bo buffer(int arg, size_t bytes) {
        xrt::bo bo(device_, bytes, static_cast<unsigned>(groups_.at(arg)));
        poison(bo, bytes, nullptr);
        return bo;
    }
    /// Buffer in a named bank (e.g. "HBM[0]") of an argument connected to several banks: an
    /// argument read while other ports stream from its default bank can stall behind their
    /// responses in that memory channel (the int8 DSA's query hung behind key reader 0 on HBM[1]).
    xrt::bo buffer_in_bank(const std::string& tag, size_t bytes) {
        xrt::bo bo(device_, bytes, static_cast<unsigned>(bank_index(tag)));
        poison(bo, bytes, nullptr);
        return bo;
    }
    int bank_index(const std::string& tag) const;
    static void poison(xrt::bo& bo, size_t bytes, char* host) {
        static const bool all = [] {
            const char* e = std::getenv("HETEROLLM_XRT_POISON");
            return e && std::string(e) == "1";
        }();
        if (!bytes || (!all && bytes > (size_t(1) << 20))) return;
        if (host) {
            std::memset(host, 0xff, bytes);
            bar_written(host + bytes - 1);
        } else {
            std::vector<uint8_t> p(bytes, 0xff);
            upload(bo, p.data(), bytes);
        }
    }
    bool direct() const { return ip_.has_value(); }

    /// Write `n` bytes at `offset` and push them to the device.
    static void upload(xrt::bo& bo, const void* src, size_t n, size_t offset = 0) {
        bo.write(src, n, offset);
        dma_sync(bo, XCL_BO_SYNC_BO_TO_DEVICE, n, offset);
    }
    static void download(xrt::bo& bo, void* dst, size_t n, size_t offset = 0) {
        dma_sync(bo, XCL_BO_SYNC_BO_FROM_DEVICE, n, offset);
        bo.read(dst, n, offset);
    }

    /// Kernel-argument buffer the host accesses in place: an XRT p2p buffer in
    /// the argument's bank, mapped through the PCIe BAR (a transfer is a memcpy,
    /// no DMA round trip), when P2P is on and `bytes` is at most
    /// HETEROLLM_P2P_MAX_MB; otherwise a normal buffer moved by DMA.
    struct Mapped {
        xrt::bo bo;
        char* host = nullptr;
        void write(const void* src, size_t n, size_t offset = 0) {
            if (host) {
                std::memcpy(host + offset, src, n);
                if (n) bar_written(host + offset + n - 1);
            } else {
                upload(bo, src, n, offset);
            }
        }
        void read(void* dst, size_t n, size_t offset = 0) {
            if (host) {
                bar_fence();
                std::memcpy(dst, host + offset, n);
            } else {
                download(bo, dst, n, offset);
            }
        }
    };
    Mapped mapped_buffer(int arg, size_t bytes);

private:
    friend class XrtRun;
    XrtKernel(const std::string& xclbin, const std::string& kernel_name);
    xrt::device device_;
    xrt::uuid uuid_;
    std::string xclbin_;
    std::vector<xrt::xclbin::mem> mems_;  // memory banks of the loaded xclbin (bank_index)
    std::optional<xrt::kernel> kernel_;  // XRT-scheduled runs
    std::optional<xrt::ip> ip_;          // direct control
    std::vector<int> groups_;            // memory bank per argument
    std::vector<uint32_t> offsets_;      // control-register offset per argument
    std::mutex run_mu_;                  // one direct run at a time
    std::map<uint32_t, uint32_t> written_;  // control-register words as last written
    void write_(uint32_t offset, uint32_t value) {
        auto it = written_.find(offset);
        if (it != written_.end() && it->second == value) return;
        ip_->write_register(offset, value);
        written_[offset] = value;
    }
};

/// One invocation of a kernel with its own arguments, like xrt::run: through XRT's
/// scheduler, or (XrtKernel::direct) by writing the arguments to the compute unit's
/// control registers, setting ap_start and polling ap_done.
class XrtRun {
public:
    XrtRun() = default;
    explicit XrtRun(std::shared_ptr<XrtKernel> k) : k_(std::move(k)) {
        if (!k_->direct()) run_.emplace(*k_->kernel_);
    }
    void set_arg(int i, const xrt::bo& bo) {
        if (run_) {
            run_->set_arg(i, bo);
            return;
        }
        reg_(i, bo.address(), 8);
        if (bo.get_flags() == xrt::bo::flags::p2p) {  // host-mapped HBM: flushed at start()
            xrt::bo b = bo;
            char* m = b.map<char*>();
            bar_[i] = m + b.size() - 1;
        } else {
            bar_.erase(i);
        }
    }
    template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
    void set_arg(int i, T v) {
        if (run_) run_->set_arg(i, v);
        else reg_(i, static_cast<uint64_t>(static_cast<std::make_unsigned_t<T>>(v)), sizeof(T));
    }
    void set_arg(int i, float v) {
        if (run_) {
            run_->set_arg(i, v);
            return;
        }
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        reg_(i, bits, 4);
    }
    void start() {
        if (run_) {
            run_->start();
            return;
        }
        lock_ = std::unique_lock<std::mutex>(k_->run_mu_);
        // Host stores into host-mapped argument buffers (wrappers and transfers write them in
        // place) land in HBM before the kernel starts reading.
        if (bar_.empty()) bar_fence();
        for (const auto& b : bar_) bar_written(b.second);
        for (const Reg& r : regs_) {  // registers keep their values: write only the changed words
            k_->write_(r.offset, static_cast<uint32_t>(r.value));
            if (r.bytes > 4) k_->write_(r.offset + 4, static_cast<uint32_t>(r.value >> 32));
        }
        k_->ip_->write_register(0, 0x1);  // ap_start
    }
    void wait() {
        if (run_) {
            finish_run(*run_);
            return;
        }
        while (!(k_->ip_->read_register(0) & 0x2)) {  // ap_done (clear on read)
        }
        bar_fence();  // host loads of the results stay after the poll that saw ap_done
        lock_ = {};
    }

private:
    struct Reg {
        uint32_t offset;
        uint64_t value;
        size_t bytes;
    };
    void reg_(int i, uint64_t v, size_t bytes) {
        const uint32_t off = k_->offsets_.at(static_cast<size_t>(i));
        for (Reg& r : regs_)
            if (r.offset == off) {
                r = {off, v, bytes};
                return;
            }
        regs_.push_back({off, v, bytes});
    }
    std::shared_ptr<XrtKernel> k_;
    std::optional<xrt::run> run_;
    std::vector<Reg> regs_;
    std::map<int, const char*> bar_;  // last mapped byte of each host-mapped buffer argument
    std::unique_lock<std::mutex> lock_;
};

}  // namespace fpga
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_FPGA_XRT_KERNEL_H_
