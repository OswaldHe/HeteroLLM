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
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <cstdlib>
#include <memory>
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

/// tapa::invoke that, for an RTL co-simulation (".xo"), reports the simulated
/// kernel time (from the xsim log) plus the launch overhead to SimClock in
/// place of the simulation's wall time (see heterollm::SimClock). The xsim work
/// directory is kept when HETEROLLM_KEEP_XOSIM is set.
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
    // An untimed run (HETEROLLM_COSIM_SETTLE, e.g. the profiler's settling forward):
    // software simulation gives the same results without the RTL simulation's cost.
    if (std::getenv("HETEROLLM_COSIM_SETTLE")) return tapa::invoke(std::forward<F>(f), std::string(), std::forward<Args>(args)...);
    // Everything from here on (work-directory setup, simulation, log parsing,
    // cleanup) is cosim bookkeeping, replaced by the simulated kernel time.
    const auto t0 = std::chrono::steady_clock::now();
    static int run = 0;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("hl_xosim_" + std::to_string(::getpid()) + "_" + std::to_string(run++));
    gflags::SetCommandLineOption("xosim_work_dir", dir.c_str());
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
    SimClock::add(wall, sim_ns * 1e-3 * cosim_clock_scale() + cosim_launch_us());
    return ns;
}

/// The XRT device the wrappers use (HETEROLLM_XRT_DEVICE, default 0) with `xclbin` loaded.
xrt::device& loaded_device(const std::string& xclbin);

class XrtKernel {
public:
    /// Device (HETEROLLM_XRT_DEVICE, default 0) and kernel, programmed once per (xclbin, kernel).
    static std::shared_ptr<XrtKernel> get(const std::string& xclbin, const std::string& kernel_name);

    /// Buffer in the HBM bank connected to kernel argument `arg`.
    xrt::bo buffer(int arg, size_t bytes) { return xrt::bo(device_, bytes, kernel_.group_id(arg)); }
    xrt::kernel& kernel() { return kernel_; }

    /// Write `n` bytes at `offset` and push them to the device.
    static void upload(xrt::bo& bo, const void* src, size_t n, size_t offset = 0) {
        bo.write(src, n, offset);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, n, offset);
    }
    static void download(xrt::bo& bo, void* dst, size_t n, size_t offset = 0) {
        bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, n, offset);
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
            if (host) std::memcpy(host + offset, src, n);
            else upload(bo, src, n, offset);
        }
        void read(void* dst, size_t n, size_t offset = 0) {
            if (host) std::memcpy(dst, host + offset, n);
            else download(bo, dst, n, offset);
        }
    };
    Mapped mapped_buffer(int arg, size_t bytes);

private:
    XrtKernel(const std::string& xclbin, const std::string& kernel_name);
    xrt::device device_;
    xrt::uuid uuid_;
    xrt::kernel kernel_;
};

}  // namespace fpga
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_FPGA_XRT_KERNEL_H_
