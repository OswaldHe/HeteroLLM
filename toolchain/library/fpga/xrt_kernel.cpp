/**
 * @file xrt_kernel.cpp
 * @brief XRT device/kernel cache for the DF wrappers. Compiled with TAPA=1.
 */
#include "xrt_kernel.h"

#include <cstdlib>
#include <map>
#include <mutex>

namespace heterollm {
namespace fpga {

XrtKernel::XrtKernel(const std::string& xclbin, const std::string& kernel_name) {
    const char* idx = std::getenv("HETEROLLM_XRT_DEVICE");
    device_ = xrt::device(idx ? static_cast<unsigned>(std::atoi(idx)) : 0u);
    uuid_ = device_.load_xclbin(xclbin);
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

}  // namespace fpga
}  // namespace heterollm
