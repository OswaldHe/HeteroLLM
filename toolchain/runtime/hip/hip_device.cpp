/**
 * @file hip_device.cpp
 * @brief Dense handler for AMD GPUs (HIP). Compiled with hipcc when HIP=1.
 */
#include <hip/hip_runtime.h>

#include <cctype>

#include <map>
#include <memory>
#include <string>

#include "heterollm/device.h"
#include "heterollm/runtime/devices.h"

namespace heterollm {
namespace hip {
namespace {

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw Error(std::string(what) + ": " + hipGetErrorString(e));
}

class HipBuffer : public DeviceBuffer {
public:
    HipBuffer(size_t bytes) : DeviceBuffer(Location::DENSE, bytes) {
        if (bytes) check(hipMalloc(&ptr_, bytes), "hipMalloc");
    }
    ~HipBuffer() override {
        if (ptr_) (void)hipFree(ptr_);
    }
    void* data() override { return ptr_; }
    bool host_accessible() const override { return false; }
    void read_to_host(void* dst, size_t n) override { check(hipMemcpy(dst, ptr_, n, hipMemcpyDeviceToHost), "D2H"); }
    void write_from_host(const void* src, size_t n) override {
        check(hipMemcpy(ptr_, src, n, hipMemcpyHostToDevice), "H2D");
    }
    bool copy_to_peer(DeviceBuffer& dst, size_t n) override {
        if (auto* d = dynamic_cast<HipBuffer*>(&dst)) {
            check(hipMemcpy(d->ptr_, ptr_, n, hipMemcpyDeviceToDevice), "D2D");
            return true;
        }
        if (void* peer = dst.peer_ptr()) {  // GPU -> FPGA HBM, peer to peer
            check(hipMemcpy(peer, ptr_, n, hipMemcpyDeviceToDevice), "P2P write");
            return true;
        }
        return false;
    }

private:
    void* ptr_ = nullptr;
};

class HipHandler : public DeviceHandler {
public:
    explicit HipHandler(int device) : device_(device) {
        check(hipSetDevice(device), "hipSetDevice");
        hipDeviceProp_t prop;
        check(hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties");
        std::string arch = prop.gcnArchName;
        arch = arch.substr(0, arch.find(':'));
        static const std::map<std::string, std::string> names{{"gfx90a", "mi210"}, {"gfx942", "mi300"}};
        name_ = names.count(arch) ? names.at(arch) : arch;
    }
    Location location() const override { return Location::DENSE; }
    std::string name() const override { return name_; }
    bool emulated() const override { return false; }
    std::shared_ptr<DeviceBuffer> allocate(size_t bytes) override { return std::make_shared<HipBuffer>(bytes); }
    void synchronize() override { check(hipDeviceSynchronize(), "hipDeviceSynchronize"); }

private:
    int device_;
    std::string name_;
};

}  // namespace

bool available() {
    int n = 0;
    return hipGetDeviceCount(&n) == hipSuccess && n > 0;
}

void install(int device) { UnifiedRuntime::get().set_handler(std::make_shared<HipHandler>(device)); }

void* register_peer(void* mapped, size_t bytes) {
    if (hipHostRegister(mapped, bytes, hipHostRegisterMapped | hipHostRegisterIoMemory) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }
    void* dev = nullptr;
    if (hipHostGetDevicePointer(&dev, mapped, 0) != hipSuccess) {
        (void)hipHostUnregister(mapped);
        (void)hipGetLastError();
        return nullptr;
    }
    return dev;
}

void unregister_peer(void* mapped) { (void)hipHostUnregister(mapped); }

void copy_peer(void* dst, const void* src, size_t bytes) {
    check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice), "P2P copy");
}

std::string pci_bus_id(int device) {
    char id[64] = {};
    if (hipDeviceGetPCIBusId(id, sizeof(id), device) != hipSuccess) return "";
    std::string s(id);
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}  // namespace hip
}  // namespace heterollm
