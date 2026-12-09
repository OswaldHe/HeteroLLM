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

#include <string>

namespace heterollm {
namespace hip {
/// True if built with HIP and a GPU is visible.
bool available();
/// Install the HIP dense handler for GPU `device` (process-wide).
void install(int device = 0);
}  // namespace hip

namespace tapa_df {
/// True if built with TAPA support.
bool available();
/// Install the TAPA dataflow handler; `name` is the device name used for
/// system detection (e.g. "u55c"), `bitstream` empty = software simulation.
void install(const std::string& name, const std::string& bitstream);
/// Bitstream configured by install() ("" = csim).
const std::string& bitstream();
}  // namespace tapa_df
}  // namespace heterollm

#endif  // HETEROLLM_RUNTIME_DEVICES_H_
