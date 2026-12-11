// GPU <-> FPGA peer-to-peer transfers through the unified runtime (paper Sec.
// VII-A): with a deployment bitstream installed, DF buffers are XRT P2P buffers
// in U55C HBM registered with the GPU, and GPU <-> FPGA transfers are single
// DMAs. Needs an MI210 + U55C node and HETEROLLM_P2P_XCLBIN (any U55C .xclbin);
// HETEROLLM_P2P_PROFILE=<path> also writes the measured bandwidth per size.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <numeric>

#include "doctest.h"
#include "heterollm/device.h"
#include "heterollm/runtime/devices.h"
#include "json.hpp"

using namespace heterollm;

#ifdef HETEROLLM_WITH_TAPA
TEST_CASE("hw: GPU<->FPGA P2P transfers are exact (direct when the card's P2P BAR is on)") {
    const char* xclbin = std::getenv("HETEROLLM_P2P_XCLBIN");
    if (!xclbin || !hip::available()) {
        MESSAGE("needs HETEROLLM_P2P_XCLBIN and a GPU: skipped");
        return;
    }
    hip::install(0);
    tapa_df::install("u55c", xclbin);
    auto& rt = UnifiedRuntime::get();
    nlohmann::json profile = nlohmann::json::array();
    for (size_t bytes : {size_t{4} << 10, size_t{64} << 10, size_t{1} << 20, size_t{16} << 20, size_t{64} << 20}) {
        CAPTURE(bytes);
        auto gpu = rt.handler(Location::DENSE).allocate(bytes);
        auto df = rt.handler(Location::DF).allocate(bytes);
        if (!df->peer_ptr()) {  // the shell's P2P BAR is off (sysfs p2p_enable): host-staged, still exact
            MESSAGE("P2P is disabled on this card: GPU<->FPGA transfers are staged through the host");
        }
        std::vector<uint8_t> pattern(bytes), back(bytes);
        std::iota(pattern.begin(), pattern.end(), static_cast<uint8_t>(bytes % 251));
        auto timed = [&](DeviceBuffer& src, DeviceBuffer& dst) {
            const int reps = bytes >= (16u << 20) ? 5 : 50;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) rt.comm().transfer(src, dst, bytes);
            rt.handler(Location::DENSE).synchronize();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        };
        // GPU -> FPGA HBM, verified through the host mapping of the FPGA buffer.
        gpu->write_from_host(pattern.data(), bytes);
        const double w_us = timed(*gpu, *df);
        df->read_to_host(back.data(), bytes);
        CHECK(back == pattern);
        // FPGA HBM -> GPU, verified through a GPU -> host copy.
        std::reverse(pattern.begin(), pattern.end());
        df->write_from_host(pattern.data(), bytes);
        const double r_us = timed(*df, *gpu);
        gpu->read_to_host(back.data(), bytes);
        CHECK(back == pattern);
        MESSAGE(bytes << " B: GPU->FPGA " << w_us << " us (" << bytes / w_us * 1e-3 << " GB/s), FPGA->GPU " << r_us
                      << " us (" << bytes / r_us * 1e-3 << " GB/s)");
        profile.push_back({{"bytes", bytes}, {"dense_to_df_us", w_us}, {"df_to_dense_us", r_us},
                           {"direct", df->peer_ptr() != nullptr}});
    }
    if (const char* out = std::getenv("HETEROLLM_P2P_PROFILE")) std::ofstream(out) << profile.dump(1) << "\n";
    rt.reset();
}
#endif
