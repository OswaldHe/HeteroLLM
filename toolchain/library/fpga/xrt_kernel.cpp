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
Loaded& loaded(const std::string& xclbin) {
    static std::mutex mu;
    static std::map<std::string, Loaded> cache;  // one device handle, xclbin loaded once
    std::lock_guard<std::mutex> g(mu);
    auto it = cache.find(xclbin);
    if (it == cache.end()) {
        const char* idx = std::getenv("HETEROLLM_XRT_DEVICE");
        Loaded l;
        l.device = xrt::device(idx ? static_cast<unsigned>(std::atoi(idx)) : 0u);
        l.uuid = l.device.load_xclbin(xclbin);
        it = cache.emplace(xclbin, std::move(l)).first;
    }
    return it->second;
}
}  // namespace

xrt::device& loaded_device(const std::string& xclbin) { return loaded(xclbin).device; }

XrtKernel::XrtKernel(const std::string& xclbin, const std::string& kernel_name) {
    Loaded& l = loaded(xclbin);
    device_ = l.device;
    uuid_ = l.uuid;
    kernel_ = xrt::kernel(device_, uuid_, kernel_name);
}

std::shared_ptr<XrtKernel> XrtKernel::get(const std::string& xclbin, const std::string& kernel_name) {
    static std::mutex mu;
    static std::map<std::string, std::shared_ptr<XrtKernel>> cache;
    std::lock_guard<std::mutex> g(mu);
    auto& k = cache[xclbin + "|" + kernel_name];
    if (!k) k.reset(new XrtKernel(xclbin, kernel_name));
    return k;
}

XrtKernel::Mapped XrtKernel::mapped_buffer(int arg, size_t bytes) {
    const char* on = std::getenv("HETEROLLM_P2P");
    const char* mb = std::getenv("HETEROLLM_P2P_MAX_MB");
    if (!(on && std::string(on) == "0") && bytes <= static_cast<size_t>((mb ? std::atof(mb) : 4.0) * (1u << 20))) {
        try {
            xrt::bo bo(device_, std::max<size_t>(bytes, 64), xrt::bo::flags::p2p, kernel_.group_id(arg));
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
