/**
 * @file xrt_kernel.cpp
 * @brief XRT device/kernel cache for the DF wrappers. Compiled with TAPA=1.
 */
#include "xrt_kernel.h"

#include "heterollm/runtime/devices.h"

#include <cstdlib>
#include <map>
#include <mutex>

namespace heterollm {
namespace fpga {

namespace {
struct Loaded {
    xrt::device device;
    xrt::uuid uuid;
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
        l.device = xrt::device(idx ? static_cast<unsigned>(std::atoi(idx)) : 0u);
        l.uuid = l.device.load_xclbin(xclbin);
        cache = std::move(l);
        current() = xclbin;
    }
    return cache;
}
}  // namespace

xrt::device& loaded_device(const std::string& xclbin) { return loaded(xclbin).device; }

XrtKernel::XrtKernel(const std::string& xclbin, const std::string& kernel_name) {
    Loaded& l = loaded(xclbin);
    device_ = l.device;
    uuid_ = l.uuid;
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

XrtKernel::Mapped XrtKernel::mapped_buffer(int arg, size_t bytes) {
    const char* on = std::getenv("HETEROLLM_P2P");
    const char* mb = std::getenv("HETEROLLM_P2P_MAX_MB");
    if (!(on && std::string(on) == "0") && bytes <= static_cast<size_t>((mb ? std::atof(mb) : 4.0) * (1u << 20))) {
        try {
            xrt::bo bo(device_, std::max<size_t>(bytes, 64), xrt::bo::flags::p2p, static_cast<unsigned>(groups_.at(arg)));
            char* host = bo.map<char*>();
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
