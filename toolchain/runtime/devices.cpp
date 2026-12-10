/**
 * @file devices.cpp
 * @brief DF handler for TAPA-launched FPGA kernels, and stubs for hardware
 *        support that was not compiled in.
 */
#include <memory>

#include "heterollm/device.h"
#include "heterollm/runtime/devices.h"

namespace heterollm {

#ifndef HETEROLLM_WITH_HIP
namespace hip {
bool available() { return false; }
void install(int) { throw NotImplementedError("HeteroLLM was built without HIP support (make HIP=1)"); }
std::string pci_bus_id(int) { return ""; }
void* register_peer(void*, size_t) { return nullptr; }
void unregister_peer(void*) {}
void copy_peer(void*, const void*, size_t) { throw NotImplementedError("HeteroLLM was built without HIP support"); }
}  // namespace hip
#endif

namespace tapa_df {
namespace {
std::string& bitstream_ref() {
    static std::string b;
    return b;
}

/// DF-resident data is staged in host memory; the TAPA launch moves it to the
/// FPGA (or the software simulation reads it directly). Not emulated: stages
/// without a native dataflow kernel cannot run here.
class TapaHandler : public DeviceHandler {
public:
    explicit TapaHandler(std::string name) : name_(std::move(name)) {}
    Location location() const override { return Location::DF; }
    std::string name() const override { return name_; }
    bool emulated() const override { return false; }
    std::shared_ptr<DeviceBuffer> allocate(size_t bytes) override {
#ifdef HETEROLLM_WITH_TAPA
        const std::string& bit = bitstream_ref();
        if (bit.size() > 7 && bit.compare(bit.size() - 7, 7, ".xclbin") == 0)
            if (auto b = make_p2p_buffer(bit, bytes)) return b;
#endif
        return std::make_shared<HostBuffer>(Location::DF, bytes);
    }

private:
    std::string name_;
};
}  // namespace

#ifdef HETEROLLM_WITH_TAPA
bool available() { return true; }
#else
bool available() { return false; }
#endif

void install(const std::string& name, const std::string& bitstream) {
    if (!available()) throw NotImplementedError("HeteroLLM was built without TAPA support (make TAPA=1)");
    bitstream_ref() = bitstream;
    UnifiedRuntime::get().set_handler(std::make_shared<TapaHandler>(name));
}

const std::string& bitstream() { return bitstream_ref(); }
#ifndef HETEROLLM_WITH_TAPA
std::string pci_bdf() { return ""; }  // with TAPA=1: library/fpga/xrt_kernel.cpp
#endif
}  // namespace tapa_df
}  // namespace heterollm
