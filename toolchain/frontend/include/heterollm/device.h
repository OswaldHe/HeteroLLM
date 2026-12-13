/**
 * @file device.h
 * @brief Unified runtime interface: per-location device handlers and the
 *        communication handler (Fig. 1, "Unified Runtime").
 *
 * Data objects allocate and transfer their buffers exclusively through the
 * UnifiedRuntime, so the same pipeline runs on emulated devices (host memory,
 * used for development and tests) or on real devices once a dense handler
 * (e.g. HIP) or dataflow handler (e.g. XRT) is installed.
 */
#ifndef HETEROLLM_DEVICE_H_
#define HETEROLLM_DEVICE_H_

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "errors.h"
#include "location.h"

namespace heterollm {

/// A buffer living on one location. `data()` is a host pointer for host
/// accessible buffers, or a device handle/pointer otherwise.
class DeviceBuffer {
public:
    DeviceBuffer(Location loc, size_t bytes) : loc_(loc), bytes_(bytes) {}
    virtual ~DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    virtual void* data() = 0;
    virtual bool host_accessible() const = 0;
    Location location() const { return loc_; }
    size_t bytes() const { return bytes_; }

    /// Host <-> buffer copies (device buffers override; host buffers memcpy).
    virtual void read_to_host(void* dst, size_t n) { std::memcpy(dst, data(), n); }
    virtual void write_from_host(const void* src, size_t n) { std::memcpy(data(), src, n); }
    /// Around direct host access to data() of a host-accessible device buffer (e.g. FPGA HBM
    /// mapped through a write-combining PCIe BAR): after host stores, before host loads.
    virtual void host_wrote(size_t /*n*/) {}
    virtual void host_will_read() {}
    /// Direct device-to-device path (e.g. GPU<->FPGA P2P); false = not available.
    virtual bool copy_to_peer(DeviceBuffer& /*dst*/, size_t /*n*/) { return false; }
    /// Address of this buffer in the dense unit's (GPU's) address space when it
    /// lives in another device's memory exposed for peer-to-peer access (an FPGA
    /// P2P buffer registered with the GPU); nullptr otherwise.
    virtual void* peer_ptr() { return nullptr; }

private:
    Location loc_;
    size_t bytes_;
};

/// 64-byte aligned host allocation (used by HOST and emulated devices).
class HostBuffer : public DeviceBuffer {
public:
    HostBuffer(Location loc, size_t bytes) : DeviceBuffer(loc, bytes) {
        size_t rounded = ((bytes + 63) / 64) * 64;
        ptr_ = rounded ? std::aligned_alloc(64, rounded) : nullptr;
        if (rounded && !ptr_) throw std::bad_alloc();
    }
    ~HostBuffer() override { std::free(ptr_); }
    void* data() override { return ptr_; }
    bool host_accessible() const override { return true; }

private:
    void* ptr_ = nullptr;
};

/// Handler for one device location (Dense Handler / DF Handler in Fig. 1).
class DeviceHandler {
public:
    virtual ~DeviceHandler() = default;
    virtual Location location() const = 0;
    /// Short device name used for system detection, e.g. "mi210" or "emulated".
    virtual std::string name() const = 0;
    /// Emulated handlers keep data in host memory; stages without a native
    /// kernel then fall back to their functional definition.
    virtual bool emulated() const = 0;
    virtual std::shared_ptr<DeviceBuffer> allocate(size_t bytes) = 0;
    virtual void synchronize() {}
};

class EmulatedHandler : public DeviceHandler {
public:
    explicit EmulatedHandler(Location loc) : loc_(loc) {}
    Location location() const override { return loc_; }
    std::string name() const override { return loc_ == Location::HOST ? "host" : "emulated"; }
    bool emulated() const override { return true; }
    std::shared_ptr<DeviceBuffer> allocate(size_t bytes) override {
        return std::make_shared<HostBuffer>(loc_, bytes);
    }

private:
    Location loc_;
};

struct TransferRecord {
    std::string tag;  ///< slot name or "" for ad-hoc transfers
    Location src, dst;
    size_t bytes;
    double us;
};

/// Cross-device communication (Comm. Handler in Fig. 1).
class CommHandler {
public:
    virtual ~CommHandler() = default;
    virtual std::string name() const = 0;
    virtual void transfer(DeviceBuffer& src, DeviceBuffer& dst, size_t bytes) = 0;
};

/// Generic communication: memcpy between host-accessible buffers, the
/// buffers' own host copies otherwise, a peer path (P2P) when both device
/// buffers support it, and host staging as the last resort.
/// Simulated device time inside a stage (e.g. RTL co-simulation of an FPGA
/// kernel): the stage timer replaces the wall time spent simulating with the
/// simulated device time, so profiles of a simulated device are estimates of
/// the real one.
class SimClock {
public:
    static void add(double wall_us, double device_us) {
        auto& s = state();
        s.wall_us += wall_us;
        s.device_us += device_us;
    }
    /// (simulated wall us, device us) since the last take().
    static std::pair<double, double> take() {
        auto& s = state();
        std::pair<double, double> r{s.wall_us, s.device_us};
        s = {};
        return r;
    }

private:
    struct State {
        double wall_us = 0.0, device_us = 0.0;
    };
    static State& state() {
        static thread_local State s;
        return s;
    }
};

class HostCommHandler : public CommHandler {
public:
    std::string name() const override { return "host"; }
    void transfer(DeviceBuffer& src, DeviceBuffer& dst, size_t bytes) override {
        if (!bytes) return;
        // Device to device (e.g. GPU <-> FPGA P2P) before any path through host memory.
        if (src.location() != Location::HOST && dst.location() != Location::HOST && src.location() != dst.location() &&
            src.copy_to_peer(dst, bytes))
            return;
        if (src.host_accessible() && dst.host_accessible()) {
            if (dst.location() == Location::HOST) src.read_to_host(dst.data(), bytes);
            else dst.write_from_host(src.data(), bytes);
        } else if (dst.host_accessible()) {
            src.read_to_host(dst.data(), bytes);
            dst.host_wrote(bytes);
        } else if (src.host_accessible()) {
            src.host_will_read();
            dst.write_from_host(src.data(), bytes);
        } else if (!src.copy_to_peer(dst, bytes)) {
            HostBuffer staging(Location::HOST, bytes);
            src.read_to_host(staging.data(), bytes);
            dst.write_from_host(staging.data(), bytes);
        }
    }
};

class UnifiedRuntime {
public:
    static UnifiedRuntime& get() {
        static UnifiedRuntime rt;
        return rt;
    }

    DeviceHandler& handler(Location loc) { return *handlers_[static_cast<size_t>(loc)]; }
    CommHandler& comm() { return *comm_; }

    void set_handler(std::shared_ptr<DeviceHandler> h) { handlers_[static_cast<size_t>(h->location())] = std::move(h); }
    void set_comm(std::shared_ptr<CommHandler> c) { comm_ = std::move(c); }
    /// Restore emulated handlers for every location (used by tests).
    void reset() {
        for (Location l : kAllLocations) handlers_[static_cast<size_t>(l)] = std::make_shared<EmulatedHandler>(l);
        comm_ = std::make_shared<HostCommHandler>();
        transfers_.clear();
    }

    /// Hardware environment signature used to pick a dispatch strategy database,
    /// e.g. "emulated" or "mi210+u55c".
    std::string system_signature() {
        auto& d = handler(Location::DENSE);
        auto& f = handler(Location::DF);
        if (d.emulated() && f.emulated()) return "emulated";
        return d.name() + "+" + f.name();
    }

    void transfer(DeviceBuffer& src, DeviceBuffer& dst, size_t bytes, const std::string& tag) {
        auto t0 = std::chrono::steady_clock::now();
        comm_->transfer(src, dst, bytes);
        auto t1 = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> g(mu_);
        if (record_) transfers_.push_back({tag, src.location(), dst.location(), bytes,
                                           std::chrono::duration<double, std::micro>(t1 - t0).count()});
    }

    void set_transfer_recording(bool on) { record_ = on; }
    std::vector<TransferRecord> take_transfers() {
        std::lock_guard<std::mutex> g(mu_);
        auto out = std::move(transfers_);
        transfers_.clear();
        return out;
    }

private:
    UnifiedRuntime() { reset(); }
    std::shared_ptr<DeviceHandler> handlers_[3];
    std::shared_ptr<CommHandler> comm_;
    std::vector<TransferRecord> transfers_;
    bool record_ = true;
    std::mutex mu_;
};

}  // namespace heterollm

#endif  // HETEROLLM_DEVICE_H_
