/**
 * @file xrt_kernel.cpp
 * @brief XRT device/kernel cache for the DF wrappers. Compiled with TAPA=1.
 */
#include "xrt_kernel.h"

#include "heterollm/runtime/devices.h"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <cstdio>

namespace heterollm {
namespace fpga {

namespace {
struct Loaded {
    xrt::device device;
    xrt::uuid uuid;
    xrt::xclbin xclbin;  // the parsed file the device was programmed with
};
std::recursive_mutex& mu() {  // the loaded bitstream and its kernels (XrtKernel's constructor re-enters)
    static std::recursive_mutex m;
    return m;
}
std::string& current() {
    static std::string c;
    return c;
}
std::map<std::string, std::shared_ptr<XrtKernel>>& kernels() {  // of the loaded bitstream, kept alive
    static std::map<std::string, std::shared_ptr<XrtKernel>> k;
    return k;
}
/// The device with `xclbin` loaded. One bitstream at a time: XRT refuses to load another
/// while handles to the current one are open ("Xclbin on card is in use"), so switching
/// first drops the cached kernels of the old one (wrappers must have released theirs),
/// whoever asks for the new one (a kernel lookup or a DF buffer allocation).
Loaded& loaded(const std::string& xclbin) {
    static Loaded cache;
    std::lock_guard<std::recursive_mutex> g(mu());
    if (current() != xclbin) {
        kernels().clear();
        cache = Loaded{};
        current().clear();
        const char* idx = std::getenv("HETEROLLM_XRT_DEVICE");
        Loaded l;
        // A card can be resetting when a process starts (the U55C reset itself after every
        // process that ran the int8 DSA bitstream): retry the open for up to two minutes.
        for (int attempt = 0;; ++attempt) {
            try {
                l.device = xrt::device(idx ? static_cast<unsigned>(std::atoi(idx)) : 0u);
                break;
            } catch (const std::exception& e) {
                if (attempt >= 60) throw;
                if (attempt == 0) std::fprintf(stderr, "heterollm: %s; retrying\n", e.what());
                std::this_thread::sleep_for(std::chrono::seconds(2));
            }
        }
        l.xclbin = xrt::xclbin(xclbin);
        l.uuid = l.device.load_xclbin(l.xclbin);
        cache = std::move(l);
        current() = xclbin;
    }
    return cache;
}
}  // namespace

xrt::device& loaded_device(const std::string& xclbin) { return loaded(xclbin).device; }

namespace {
inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

/// One transfer at a time, handed over through `state_` (0 idle, 1 posted, 2 done).
class DmaWorker {
public:
    static DmaWorker& get() {
        static DmaWorker* w = new DmaWorker;  // never destroyed: the detached thread may outlive main
        return *w;
    }
    void sync(xrt::bo& bo, xclBOSyncDirection dir, size_t n, size_t offset) {
        std::lock_guard<std::mutex> one(callers_);
        bo_ = &bo;
        dir_ = dir;
        n_ = n;
        offset_ = offset;
        err_ = nullptr;
        {
            std::lock_guard<std::mutex> g(mu_);
            state_.store(1, std::memory_order_release);
        }
        const auto posted = std::chrono::steady_clock::now();
        cv_.notify_one();
        while (state_.load(std::memory_order_acquire) != 2) cpu_relax();
        state_.store(0, std::memory_order_relaxed);
        if (verbose()) {  // where a small transfer's time goes: hand-over, the sync itself, hand-back
            const auto back = std::chrono::steady_clock::now();
            using us = std::chrono::duration<double, std::micro>;
            std::fprintf(stderr, "dma %s %zu B: pickup %.1f sync %.1f handback %.1f us\n",
                         dir_ == XCL_BO_SYNC_BO_TO_DEVICE ? "h2c" : "c2h", n_, us(picked_ - posted).count(),
                         us(synced_ - picked_).count(), us(back - synced_).count());
        }
        if (err_) std::rethrow_exception(err_);
    }
    static bool verbose() {
        static const bool v = std::getenv("HETEROLLM_XRT_VERBOSE") != nullptr;
        return v;
    }

private:
    DmaWorker() {
        const char* ms = std::getenv("HETEROLLM_XRT_DMA_SPIN_MS");
        spin_ = std::chrono::milliseconds(ms ? std::atoi(ms) : 20);
        std::thread([this] { loop(); }).detach();
    }
    void loop() {
        for (;;) {
            const auto until = std::chrono::steady_clock::now() + spin_;
            while (state_.load(std::memory_order_acquire) != 1) {
                if (std::chrono::steady_clock::now() > until) {
                    std::unique_lock<std::mutex> g(mu_);
                    cv_.wait(g, [this] { return state_.load(std::memory_order_acquire) == 1; });
                    break;
                }
                cpu_relax();
            }
            picked_ = std::chrono::steady_clock::now();
            try {
                bo_->sync(dir_, n_, offset_);
            } catch (...) {
                err_ = std::current_exception();
            }
            synced_ = std::chrono::steady_clock::now();
            state_.store(2, std::memory_order_release);
        }
    }
    std::mutex callers_, mu_;
    std::condition_variable cv_;
    std::atomic<int> state_{0};
    std::chrono::milliseconds spin_{20};
    xrt::bo* bo_ = nullptr;
    xclBOSyncDirection dir_ = XCL_BO_SYNC_BO_TO_DEVICE;
    size_t n_ = 0, offset_ = 0;
    std::exception_ptr err_;
    std::chrono::steady_clock::time_point picked_, synced_;  // written before state_ 2 (release)
};
}  // namespace

void dma_sync(xrt::bo& bo, xclBOSyncDirection dir, size_t n, size_t offset) {
    static const bool worker = [] {
        const char* e = std::getenv("HETEROLLM_XRT_DMA_THREAD");
        return !(e && std::string(e) == "0");
    }();
    if (worker && n <= (1u << 20))
        DmaWorker::get().sync(bo, dir, n, offset);
    else
        bo.sync(dir, n, offset);
}

int XrtKernel::bank_index(const std::string& tag) const {
    for (const auto& m : mems_)
        if (m.get_tag() == tag && m.get_used()) return static_cast<int>(m.get_index());
    throw std::runtime_error("no memory bank " + tag + " in " + xclbin_);
}

XrtKernel::XrtKernel(const std::string& xclbin, const std::string& kernel_name) {
    Loaded& l = loaded(xclbin);
    device_ = l.device;
    uuid_ = l.uuid;
    xclbin_ = xclbin;
    mems_ = l.xclbin.get_mems();
    {
        xrt::kernel k(device_, uuid_, kernel_name);
        for (int i = 0; i < 256; ++i) {
            try {
                offsets_.push_back(static_cast<uint32_t>(k.offset(static_cast<unsigned>(i))));
            } catch (...) {
                break;
            }
            int g = -1;
            try {
                g = k.group_id(i);
            } catch (...) {
            }
            groups_.push_back(g);
        }
    }  // the scheduler's context on the compute unit is released before direct control
    const char* direct = std::getenv("HETEROLLM_XRT_DIRECT");
    if (!(direct && std::string(direct) == "0"))
        for (const std::string& n : {kernel_name + ":{" + kernel_name + "}", kernel_name + ":{" + kernel_name + "_1}", kernel_name}) {
            try {
                ip_.emplace(device_, uuid_, n);
                break;
            } catch (...) {
            }
        }
    if (!ip_) kernel_.emplace(device_, uuid_, kernel_name);
}

std::shared_ptr<XrtKernel> XrtKernel::get(const std::string& xclbin, const std::string& kernel_name) {
    // Kernels of the loaded bitstream stay alive between calls (wrappers that look them up per
    // call would otherwise re-open the compute unit every time); switching bitstreams drops them.
    std::lock_guard<std::recursive_mutex> g(mu());
    loaded(xclbin);
    auto& k = kernels()[kernel_name];
    if (!k) k.reset(new XrtKernel(xclbin, kernel_name));
    return k;
}

bool p2p_usable(xrt::device& device) {
    const char* on = std::getenv("HETEROLLM_P2P");
    if (on && std::string(on) == "0") return false;
    if (on && std::string(on) == "force") return true;
    static std::mutex mu;
    static std::map<std::string, bool> known;  // per PCI function
    std::lock_guard<std::mutex> g(mu);
    std::string bdf;
    try {
        bdf = device.get_info<xrt::info::device::bdf>();
    } catch (...) {
        return false;
    }
    auto it = known.find(bdf);
    if (it != known.end()) return it->second;
    bool enabled = false;
    std::error_code ec;
    const std::filesystem::path dir = "/sys/bus/pci/devices/" + bdf;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (e.path().filename().string().rfind("p2p", 0) != 0) continue;
        std::ifstream f(e.path() / "p2p_enable");
        int v = 0;
        if (f >> v) enabled = enabled || v == 1;
    }
    if (!enabled)
        std::fprintf(stderr, "heterollm: P2P is disabled on %s (sysfs p2p_enable): FPGA buffers move by DMA\n",
                     bdf.c_str());
    return known[bdf] = enabled;
}

XrtKernel::Mapped XrtKernel::mapped_buffer(int arg, size_t bytes) {
    const char* mb = std::getenv("HETEROLLM_P2P_MAX_MB");
    if (p2p_usable(device_) && bytes <= static_cast<size_t>((mb ? std::atof(mb) : 4.0) * (1u << 20))) {
        try {
            xrt::bo bo(device_, std::max<size_t>(bytes, 64), xrt::bo::flags::p2p, static_cast<unsigned>(groups_.at(arg)));
            char* host = bo.map<char*>();
            poison(bo, bytes, host);
            return Mapped{bo, host};
        } catch (...) {  // P2P off in the shell, bank without p2p, or BAR space exhausted
        }
    }
    return Mapped{buffer(arg, bytes), nullptr};
}

}  // namespace fpga

namespace tapa_df {
std::string pci_bdf() {
    try {
        const char* idx = std::getenv("HETEROLLM_XRT_DEVICE");
        xrt::device d(idx ? static_cast<unsigned>(std::atoi(idx)) : 0u);
        return d.get_info<xrt::info::device::bdf>();
    } catch (...) {
        return "";  // no board (or no XRT driver) on this node
    }
}
}  // namespace tapa_df
}  // namespace heterollm
