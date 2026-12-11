/**
 * @file xrt_p2p.cpp
 * @brief XRT P2P buffers for DF data (see xrt_p2p.h). Compiled with TAPA=1.
 */
#include "xrt_p2p.h"

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <mutex>

#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace fpga {

XrtP2PBuffer::XrtP2PBuffer(xrt::device& device, size_t bytes, unsigned group)
    : DeviceBuffer(Location::DF, bytes), bo_(device, std::max<size_t>(bytes, 64), xrt::bo::flags::p2p, group),
      group_(group) {
    map_ = bo_.map();
    peer_ = hip::register_peer(map_, bo_.size());
}

XrtP2PBuffer::~XrtP2PBuffer() {
    if (peer_) hip::unregister_peer(map_);
}

void XrtP2PBuffer::read_to_host(void* dst, size_t n) {
    bar_fence();  // after the host's own stores into the mapping, and the kernel's completion
    std::memcpy(dst, map_, n);
}

void XrtP2PBuffer::write_from_host(const void* src, size_t n) {
    std::memcpy(map_, src, n);
    if (n) bar_written(static_cast<const char*>(map_) + n - 1);
}

void XrtP2PBuffer::host_wrote(size_t n) {
    if (n) bar_written(static_cast<const char*>(map_) + n - 1);
}

void XrtP2PBuffer::host_will_read() { bar_fence(); }

bool XrtP2PBuffer::copy_to_peer(DeviceBuffer& dst, size_t n) {
    bar_written(static_cast<const char*>(map_) + std::max<size_t>(n, 1) - 1);  // host stores before the GPU reads
    if (!peer_ || dst.location() != Location::DENSE) return false;
    hip::copy_peer(dst.data(), peer_, n);  // FPGA HBM -> GPU, peer to peer
    return true;
}

}  // namespace fpga

namespace tapa_df {

std::shared_ptr<DeviceBuffer> make_p2p_buffer(const std::string& xclbin, size_t bytes) {
    const char* on = std::getenv("HETEROLLM_P2P");
    if (on && std::string(on) == "0") return nullptr;
    const char* mb = std::getenv("HETEROLLM_P2P_MAX_MB");
    if (bytes > static_cast<size_t>((mb ? std::atof(mb) : 4.0) * (1u << 20))) return nullptr;
    static std::mutex mu;
    static std::string probed_for;
    static int group = -2;  // -2: not probed, -1: no bank accepts p2p buffers
    std::lock_guard<std::mutex> g(mu);
    try {
        xrt::device& dev = fpga::loaded_device(xclbin);
        if (probed_for != xclbin) {  // first memory bank of the bitstream that takes p2p buffers
            probed_for = xclbin;
            group = -1;
            for (unsigned mg = 0; mg < 64 && group < 0; ++mg) {
                try {
                    xrt::bo probe(dev, 4096, xrt::bo::flags::p2p, mg);
                    group = static_cast<int>(mg);
                } catch (...) {
                }
            }
        }
        if (group < 0) return nullptr;
        return std::make_shared<fpga::XrtP2PBuffer>(dev, bytes, static_cast<unsigned>(group));
    } catch (...) {
        return nullptr;  // no board, P2P disabled in the shell, or out of BAR space: host staging
    }
}

}  // namespace tapa_df
}  // namespace heterollm
