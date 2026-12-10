/**
 * @file seer_layout.h
 * @brief Input layout shared by the SeerAttention kernels
 *        (kernels/seerattention/indexer_seer_{threshold,token_budget}.h), NUM_QUERY = 1.
 *
 * Gate keys are split contiguously over 8 channels of lpc keys each. Per
 * channel: 16-key blocks of 64 lines (line 64 b + w, lane j = dims 2w, 2w+1 of
 * key 16 b + j, two int16 per 32-bit word), then the query (4 lines) and the
 * key the kernel appends at position lpc (4 lines). Padding keys and the
 * appended key are a sentinel with minimal dot product with the query.
 */
#ifndef HETEROLLM_LIBRARY_FPGA_SEER_LAYOUT_H_
#define HETEROLLM_LIBRARY_FPGA_SEER_LAYOUT_H_

#include <cstdint>
#include <vector>

namespace heterollm {
namespace lib {
namespace seer {
namespace layout {

constexpr int kChannels = 8, kDim = 128, kWords = kDim / 2;

inline uint32_t pack2(int16_t lo, int16_t hi) {
    return static_cast<uint16_t>(lo) | (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16);
}

inline std::vector<int16_t> sentinel(const int16_t* q) {
    std::vector<int16_t> s(kDim);
    for (int d = 0; d < kDim; ++d) s[d] = q[d] > 0 ? -32767 : (q[d] < 0 ? 32767 : 0);
    return s;
}

/// raw[c] = lines * 16 words; keys [n, 128] int16 (n <= 8 * lpc).
inline void pack_keys(std::vector<uint32_t> (&raw)[kChannels], const int16_t* keys, size_t n, int lpc) {
    for (auto& c : raw) c.assign(static_cast<size_t>(lpc * 4 + 8) * 16, 0u);
    for (size_t g = 0; g < n; ++g) {
        const int c = static_cast<int>(g / lpc), pos = static_cast<int>(g % lpc);
        for (int w = 0; w < kWords; ++w)
            raw[c][(static_cast<size_t>(pos / 16) * kWords + w) * 16 + pos % 16] =
                pack2(keys[g * kDim + 2 * w], keys[g * kDim + 2 * w + 1]);
    }
}

/// Per call: sentinel padding keys, the query and the appended (sentinel) key.
inline void write_query(std::vector<uint32_t> (&raw)[kChannels], const int16_t* q, size_t n, int lpc) {
    const auto s = sentinel(q);
    for (size_t g = n; g < static_cast<size_t>(lpc) * kChannels; ++g) {
        const int c = static_cast<int>(g / lpc), pos = static_cast<int>(g % lpc);
        for (int w = 0; w < kWords; ++w)
            raw[c][(static_cast<size_t>(pos / 16) * kWords + w) * 16 + pos % 16] = pack2(s[2 * w], s[2 * w + 1]);
    }
    for (int c = 0; c < kChannels; ++c)
        for (int w = 0; w < kWords; ++w) {
            raw[c][static_cast<size_t>(lpc * 4) * 16 + w] = pack2(q[2 * w], q[2 * w + 1]);
            raw[c][static_cast<size_t>(lpc * 4 + 4) * 16 + w] = pack2(s[2 * w], s[2 * w + 1]);
        }
}

/// First line of channel c that write_query rewrites: the block of its first
/// padding key, or the query; the channel's lines from there on change per call.
inline int dirty_from(int c, size_t n, int lpc) {
    const size_t lo = static_cast<size_t>(c) * lpc;
    if (n >= lo + static_cast<size_t>(lpc)) return lpc * 4;
    const int first = n > lo ? static_cast<int>(n - lo) : 0;
    return first / 16 * 64;
}
/// Bytes of channel c from line `from` to the end.
inline size_t tail_bytes(const std::vector<uint32_t>& ch, int from) { return ch.size() * 4 - size_t(from) * 64; }
}  // namespace layout
}  // namespace seer
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_FPGA_SEER_LAYOUT_H_
