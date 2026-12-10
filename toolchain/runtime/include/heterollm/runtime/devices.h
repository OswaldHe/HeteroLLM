/**
 * @file devices.h
 * @brief Hardware handlers of the unified runtime (compiled in with HIP=1 / TAPA=1).
 *
 *   hip::install(dev)        Dense Handler: AMD GPU through HIP (hipMalloc'ed buffers)
 *   tapa::install(name)      DF Handler: FPGA kernels launched through TAPA; DF-resident
 *                            data is staged in host memory and moved by the kernel launch
 *                            (bitstream given) or simulated in software (csim).
 * Without the corresponding build flag, available() is false and install() throws.
 */
#ifndef HETEROLLM_RUNTIME_DEVICES_H_
#define HETEROLLM_RUNTIME_DEVICES_H_

#include <memory>
#include <string>

namespace heterollm {
class DeviceBuffer;
namespace hip {
/// True if built with HIP and a GPU is visible.
bool available();
/// Install the HIP dense handler for GPU `device` (process-wide).
void install(int device = 0);
/// PCI address of GPU `device` ("0000:c1:00.0"), for power telemetry; "" without HIP.
std::string pci_bus_id(int device = 0);
/// Make host-mapped device memory of another PCIe device (an FPGA P2P buffer)
/// addressable by the GPU (hipHostRegister with IoMemory); returns the GPU
/// address, or nullptr when peer-to-peer access is not possible (or without HIP).
void* register_peer(void* mapped, size_t bytes);
void unregister_peer(void* mapped);
/// Device-to-device copy on the GPU's DMA engines (GPU and registered peer addresses).
void copy_peer(void* dst, const void* src, size_t bytes);
}  // namespace hip

namespace tapa_df {
/// True if built with TAPA support.
bool available();
/// Install the TAPA dataflow handler; `name` is the device name used for
/// system detection (e.g. "u55c"), `bitstream` empty = software simulation.
void install(const std::string& name, const std::string& bitstream);
/// Bitstream configured by install() ("" = csim).
const std::string& bitstream();
/// PCI address of the XRT device the wrappers use (HETEROLLM_XRT_DEVICE, default 0),
/// for power telemetry; "" without XRT or without a board.
std::string pci_bdf();
/// DF buffer for a deployment bitstream: an XRT P2P buffer in FPGA HBM, registered
/// with the GPU when one is installed (HETEROLLM_P2P=0 disables). Per-call data
/// (queries, ids, outputs) goes P2P; buffers above HETEROLLM_P2P_MAX_MB (default 4)
/// stay host-staged, since wrappers read memory-side data on the host once per
/// version to pack it into resident kernel buffers (host reads of FPGA HBM cross
/// the PCIe BAR uncached). Failures also fall back to host staging.
/// Defined in library/fpga/xrt_p2p.cpp (TAPA=1).
std::shared_ptr<DeviceBuffer> make_p2p_buffer(const std::string& xclbin, size_t bytes);
}  // namespace tapa_df
}  // namespace heterollm

#endif  // HETEROLLM_RUNTIME_DEVICES_H_
