/**
 * @file dsa_fpga.cpp
 * @brief DSA lightning indexer + top-k on the U55C (kernels/dsa_indexer/indexer_vanilla.h)
 *        as a fused ComputeRel+Retrieval stage with a native dataflow kernel.
 *
 * The kernel streams the int16 query and key vectors from 8 HBM channels,
 * 16 lanes per line: HEAD_DIM query lines (16 heads each), then for every
 * block of 16 keys HEAD_DIM lines (one dimension of 16 keys each); line i
 * lives in channel i % 8 at index i / 8. The key part is the hardware-friendly
 * layout of the persistent MemoryIndex: it is packed once per MemoryIndex
 * version and reused across forward() calls. Launches go through TAPA:
 * the configured bitstream on the FPGA, or software simulation without one.
 * Compiled with TAPA=1.
 */
#include <tapa.h>

#include "indexer_vanilla.h"

#include "../dsa.h"
#include "heterollm/runtime/devices.h"

namespace heterollm {
namespace lib {
namespace dsa {
namespace {

using Line = tapa::vec_t<ap_int<16>, 16>;
constexpr int kChannels = 8;

class FpgaIndexerTopK : public IndexerTopK {
public:
    FpgaIndexerTopK(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk, const Config& c)
        : IndexerTopK(std::move(rel), std::move(topk), "compute_rel+retrieval"), cfg_(c) {
        if (c.index_heads == NUM_INDEX_HEAD && c.d_index == HEAD_DIM && c.top_k == TOP_K)
            declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const KeyIndex& idx, const Query& q, TopKIds& out) override {
        const size_t B = idx.dim(0), L = idx.dim(1);
        if (L % 16 || L < static_cast<size_t>(TOP_K))
            throw NotImplementedError("FPGA indexer needs seq_len >= " + std::to_string(TOP_K) +
                                      " and a multiple of 16, got " + std::to_string(L));
        if (idx.version() != packed_version_ || packed_.size() != B) pack_keys_(idx);
        out.resize({B, static_cast<size_t>(TOP_K)});
        const int16_t* qi = q.data(here());
        const float* w = q.field_data<float>(1, here());
        int32_t* ids = out.data(here());
        std::vector<tapa::vec_t<float, 16>> weights(1);
        std::vector<tapa::vec_t<int, 16>> topk(TOP_K / 16);
        for (size_t b = 0; b < B; ++b) {
            auto& ch = packed_[b];
            for (int d = 0; d < HEAD_DIM; ++d) {  // query lines: dimension d of all heads
                Line line;
                for (int h = 0; h < NUM_INDEX_HEAD; ++h) line[h] = qi[(b * NUM_INDEX_HEAD + h) * HEAD_DIM + d];
                ch[d % kChannels][d / kChannels] = line;
            }
            for (int h = 0; h < NUM_INDEX_HEAD; ++h) weights[0][h] = w[b * NUM_INDEX_HEAD + h];
            tapa::invoke(indexer_top, tapa_df::bitstream(), static_cast<int>(L),
                         tapa::read_only_mmaps<Line, kChannels>(ch), tapa::read_only_mmap<tapa::vec_t<float, 16>>(weights),
                         tapa::write_only_mmap<tapa::vec_t<int, 16>>(topk));
            for (int i = 0; i < TOP_K; ++i) ids[b * TOP_K + i] = topk[i / 16][i % 16];
        }
    }

private:
    void pack_keys_(const KeyIndex& idx) {
        const size_t B = idx.dim(0), L = idx.dim(1);
        const int16_t* k = idx.data(here());
        const size_t lines = HEAD_DIM + L * HEAD_DIM / 16;
        packed_.assign(B, std::vector<std::vector<Line>>(kChannels, std::vector<Line>(lines / kChannels)));
        for (size_t b = 0; b < B; ++b)
            for (size_t blk = 0; blk < L; blk += 16)
                for (int d = 0; d < HEAD_DIM; ++d) {
                    Line line;
                    for (int i = 0; i < 16; ++i) line[i] = k[((b * L) + blk + i) * HEAD_DIM + d];
                    size_t g = HEAD_DIM + (blk / 16) * HEAD_DIM + d;
                    packed_[b][g % kChannels][g / kChannels] = line;
                }
        packed_version_ = idx.version();
    }

    Config cfg_;
    std::vector<std::vector<std::vector<Line>>> packed_;  ///< [batch][channel][line]
    uint64_t packed_version_ = ~0ull;
};

}  // namespace

std::shared_ptr<IndexerTopK> make_fpga_indexer(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk,
                                               const Config& c) {
    return std::make_shared<FpgaIndexerTopK>(std::move(rel), std::move(topk), c);
}

}  // namespace dsa
}  // namespace lib
}  // namespace heterollm
