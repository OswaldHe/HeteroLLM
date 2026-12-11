/**
 * @file xrt_p2p.h
 * @brief DF data in FPGA HBM, shared with the GPU peer to peer (paper Sec. VII-A:
 *        XRT buffers with direct host-CPU access to U55C HBM, registered for
 *        direct access from the GPU). Compiled with TAPA=1.
 *
 * An XrtP2PBuffer is an XRT p2p buffer object: the host accesses it through the
 * PCIe BAR mapping, the GPU through the same mapping registered with HIP, and
 * the FPGA kernels directly (a wrapper can pass bo() as a kernel argument when
 * the argument's HBM connectivity includes the buffer's bank). Transfers with
 * the GPU are single DMAs between GPU memory and FPGA HBM.
 */
#ifndef HETEROLLM_LIBRARY_FPGA_XRT_P2P_H_
#define HETEROLLM_LIBRARY_FPGA_XRT_P2P_H_

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>

#include "heterollm/device.h"

namespace heterollm {
namespace fpga {

class XrtP2PBuffer : public DeviceBuffer {
public:
    XrtP2PBuffer(xrt::device& device, size_t bytes, unsigned group);
    ~XrtP2PBuffer() override;
    void* data() override { return map_; }
    bool host_accessible() const override { return true; }
    /// Through the BAR mapping, ordered (see bar_written in xrt_kernel.h).
    void read_to_host(void* dst, size_t n) override;
    void write_from_host(const void* src, size_t n) override;
    void host_wrote(size_t n) override;
    void host_will_read() override;
    void* peer_ptr() override { return peer_; }
    bool copy_to_peer(DeviceBuffer& dst, size_t n) override;
    xrt::bo& bo() { return bo_; }
    unsigned group() const { return group_; }

private:
    xrt::bo bo_;
    unsigned group_;
    void* map_ = nullptr;
    void* peer_ = nullptr;
};

/// The P2P buffer behind a DF replica, or nullptr.
inline XrtP2PBuffer* as_p2p(DeviceBuffer* b) { return dynamic_cast<XrtP2PBuffer*>(b); }

}  // namespace fpga
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_FPGA_XRT_P2P_H_
