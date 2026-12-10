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
#include "kernel_includes.h"

namespace dsa_kernel {
#include "indexer_vanilla.h"
}
using namespace dsa_kernel;

#include "../dsa.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"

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
        if (idx.version() != packed_version_ && packed_.size() == B && idx.changed_from(packed_version_) == DataBase::kUnchanged) {
            for (auto& st : xrt_state_)  // the same keys: resident ones stay valid
                if (st.version == packed_version_) st.version = idx.version();
            packed_version_ = idx.version();
        }
        if (idx.version() != packed_version_ || packed_.size() != B) pack_keys_(idx);
        out.resize({B, static_cast<size_t>(TOP_K)});
        const int16_t* qi = q.data(here());
        const float* w = q.field_data<float>(1, here());
        int32_t* ids = out.data(here());
        const std::string& bit = tapa_df::bitstream();
        for (size_t b = 0; b < B; ++b) {
            auto& raw = packed_[b];
            for (int d = 0; d < HEAD_DIM; ++d)  // query lines: dimension d of all heads
                for (int h = 0; h < NUM_INDEX_HEAD; ++h)
                    raw[d % kChannels][(d / kChannels) * 16 + h] = qi[(b * NUM_INDEX_HEAD + h) * HEAD_DIM + d];
            if (fpga::is_xclbin(bit)) run_xrt_(bit, b, L, w + b * NUM_INDEX_HEAD, ids + b * TOP_K);
            else run_tapa_(bit, b, L, w + b * NUM_INDEX_HEAD, ids + b * TOP_K);
        }
    }

private:
    void run_tapa_(const std::string& bit, size_t b, size_t L, const float* w, int32_t* ids) {
        std::vector<tapa::vec_t<float, 16>> weights(1);
        for (int h = 0; h < NUM_INDEX_HEAD; ++h) weights[0][h] = w[h];
        std::vector<tapa::vec_t<int, 16>> topk(TOP_K / 16);
        fpga::timed_invoke(indexer_top, bit, static_cast<int>(L), fpga::line_views<Line, kChannels>(packed_[b]),
                     tapa::read_only_mmap<tapa::vec_t<float, 16>>(weights),
                     tapa::write_only_mmap<tapa::vec_t<int, 16>>(topk));
        for (int i = 0; i < TOP_K; ++i) ids[i] = topk[i / 16][i % 16];
    }

    /// Deployment: keys resident in HBM (uploaded once per MemoryIndex version);
    /// per call only the 128 query lines (16 per channel), weights and ids move.
    void run_xrt_(const std::string& bit, size_t b, size_t L, const float* w, int32_t* ids) {
        if (!xrt_) xrt_ = fpga::XrtKernel::get(bit, "indexer_top");
        auto& st = xrt_state_[b];
        if (st.version != packed_version_) {
            for (int c = 0; c < kChannels; ++c) {
                st.ch[c] = xrt_->buffer(1 + c, packed_[b][c].size() * 2);
                fpga::XrtKernel::upload(st.ch[c], packed_[b][c].data(), packed_[b][c].size() * 2);
            }
            st.w = xrt_->buffer(1 + kChannels, 16 * 4);
            st.ids = xrt_->buffer(2 + kChannels, TOP_K * 4);
            st.version = packed_version_;
        }
        for (int c = 0; c < kChannels; ++c)
            fpga::XrtKernel::upload(st.ch[c], packed_[b][c].data(), (HEAD_DIM / kChannels) * 16 * 2);
        float wl[16] = {};
        std::copy(w, w + NUM_INDEX_HEAD, wl);
        fpga::XrtKernel::upload(st.w, wl, sizeof(wl));
        fpga::XrtRun run(xrt_);
        run.set_arg(0, static_cast<int>(L));
        for (int c = 0; c < kChannels; ++c) run.set_arg(1 + c, st.ch[c]);
        run.set_arg(1 + kChannels, st.w);
        run.set_arg(2 + kChannels, st.ids);
        run.start();
        run.wait();
        fpga::XrtKernel::download(st.ids, ids, TOP_K * 4);
    }

    /// Lines of 16 int16: HEAD_DIM query lines, then per block of 16 keys one line per dimension;
    /// global line g lives in channel g % 8 at index g / 8.
    void pack_keys_(const KeyIndex& idx) {
        const size_t B = idx.dim(0), L = idx.dim(1);
        const int16_t* k = idx.data(here());
        const size_t lines = HEAD_DIM + L * HEAD_DIM / 16;
        packed_.assign(B, std::vector<std::vector<int16_t>>(kChannels, std::vector<int16_t>(lines / kChannels * 16)));
        for (size_t b = 0; b < B; ++b)
            for (size_t blk = 0; blk < L; blk += 16)
                for (int d = 0; d < HEAD_DIM; ++d) {
                    const size_t g = HEAD_DIM + (blk / 16) * HEAD_DIM + d;
                    int16_t* line = &packed_[b][g % kChannels][(g / kChannels) * 16];
                    for (int i = 0; i < 16; ++i) line[i] = k[((b * L) + blk + i) * HEAD_DIM + d];
                }
        packed_version_ = idx.version();
        xrt_state_.resize(B);
    }

    struct XrtState {
        xrt::bo ch[kChannels], w, ids;
        uint64_t version = ~0ull;
    };

    Config cfg_;
    std::vector<std::vector<std::vector<int16_t>>> packed_;  ///< [batch][channel][line * 16]
    uint64_t packed_version_ = ~0ull;
    std::shared_ptr<fpga::XrtKernel> xrt_;
    std::vector<XrtState> xrt_state_;
};

}  // namespace

std::shared_ptr<IndexerTopK> make_fpga_indexer_hl(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk);
std::shared_ptr<IndexerTopK> make_fpga_indexer_hl8(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk);

std::shared_ptr<IndexerTopK> make_fpga_indexer(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk,
                                               const Config& c) {
    // DeepSeek-V3.2 sizes: kernels/dsa_indexer/indexer_hl.h; otherwise the manual 16-head kernel.
    if (c.index_heads == 64 && c.d_index == 128 && c.top_k == 2048)
        return c.int8() ? make_fpga_indexer_hl8(std::move(rel), std::move(topk)) : make_fpga_indexer_hl(std::move(rel), std::move(topk));
    if (c.int8()) throw NotImplementedError("dsa: the int8 FPGA indexer needs 64 index heads, d_index 128, top_k 2048");
    return std::make_shared<FpgaIndexerTopK>(std::move(rel), std::move(topk), c);
}

}  // namespace dsa
}  // namespace lib
}  // namespace heterollm
