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

#include <chrono>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>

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

/// tapa::invoke that, for an RTL co-simulation (".xo"), reports the simulated
/// kernel time plus the launch overhead to SimClock in place of the
/// simulation's wall time (see heterollm::SimClock).
template <typename F, typename... Args>
int64_t timed_invoke(F&& f, const std::string& bitstream, Args&&... args) {
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t ns = tapa::invoke(std::forward<F>(f), bitstream, std::forward<Args>(args)...);
    if (is_xo(bitstream)) {
        const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        SimClock::add(wall, static_cast<double>(ns) * 1e-3 + cosim_launch_us());
    }
    return ns;
}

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

private:
    XrtKernel(const std::string& xclbin, const std::string& kernel_name);
    xrt::device device_;
    xrt::uuid uuid_;
    xrt::kernel kernel_;
};

}  // namespace fpga
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_FPGA_XRT_KERNEL_H_
