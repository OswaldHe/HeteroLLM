/**
 * @file location.h
 * @brief Device location attribute shared by pipeline stages and data objects.
 *
 * HeteroLLM targets a host CPU orchestrating dense, compute-centric units
 * (GPU, Tensor engines) and dataflow, SRAM-centric units (FPGA, LPU, GPSIMD,
 * wafer-scale engines). `Location` is the attribute that maps both kernels and
 * data to one of them (Section IV-C of the paper). HOST is where data enters
 * from the serving framework and where the functional definition runs.
 */
#ifndef HETEROLLM_LOCATION_H_
#define HETEROLLM_LOCATION_H_

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace heterollm {

enum class Location : uint8_t {
    HOST = 0,   ///< host CPU memory; functional (reference) kernels run here
    DENSE = 1,  ///< dense, compute-centric unit (e.g. GPU, Tensor engine)
    DF = 2,     ///< dataflow, SRAM-centric unit (e.g. FPGA, LPU, GPSIMD engine)
};

inline constexpr Location kAllLocations[] = {Location::HOST, Location::DENSE, Location::DF};
inline constexpr Location kAccelerators[] = {Location::DENSE, Location::DF};

inline const char* to_string(Location loc) {
    switch (loc) {
        case Location::HOST: return "host";
        case Location::DENSE: return "dense";
        case Location::DF: return "df";
    }
    return "unknown";
}

inline Location location_from_string(const std::string& s) {
    if (s == "host") return Location::HOST;
    if (s == "dense") return Location::DENSE;
    if (s == "df") return Location::DF;
    throw std::invalid_argument("unknown location '" + s + "' (expected host|dense|df)");
}

inline std::string to_string(const std::vector<Location>& locs) {
    std::string out = "{";
    for (size_t i = 0; i < locs.size(); ++i) {
        if (i) out += ",";
        out += to_string(locs[i]);
    }
    return out + "}";
}

}  // namespace heterollm

#endif  // HETEROLLM_LOCATION_H_
