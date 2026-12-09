/**
 * @file bm25_fpga.cpp
 * @brief BM25 scoring + top-k on the U55C as a fused ComputeRel+Retrieval
 *        stage with a native dataflow kernel. Compiled with TAPA=1.
 *
 *  variant=precomputed: kernels/bm25/indexer_bm25_pre.h (bm25_pre_top), entries
 *      token | fp16(partial) << 16; every posting is scored (HeteroLLM).
 *  variant=manual:      kernels/bm25/indexer_bm25.h (indexer_top), entries
 *      token | count << 16 plus the df table; the kernel's mod-16 restriction is
 *      part of the variant's functional definition (manual-deployment baseline).
 * The document layout (64-document super-batches over 4 channels x 16 lanes) is
 * packed once per BM25Index version. The kernels return the top-64 ids in no
 * particular order; the wrapper re-ranks them with the index's scores (score
 * descending, id ascending) and keeps top_k, matching the functional definition.
 */
#include "kernel_includes.h"

namespace bm25_pre_kernel {
#include "indexer_bm25_pre.h"
}
namespace bm25_manual_kernel {
#include "indexer_bm25.h"
}

#include <algorithm>

#include "../rag.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace lib {
namespace rag {
namespace {

using Line = tapa::vec_t<ap_uint<32>, 16>;
constexpr int kChannels = 4;
constexpr int kTopK = 64;

class FpgaBM25 : public ScoreTopK {
public:
    FpgaBM25(std::shared_ptr<BM25Score> score, std::shared_ptr<DocTopK> topk, const BM25Config& c)
        : ScoreTopK(std::move(score), std::move(topk), "compute_rel+retrieval"), cfg_(c) {
        if (c.top_k <= static_cast<size_t>(kTopK)) declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const BM25Index& idx, const QueryTokens& q, DocIds& out) override {
        const size_t N = idx.num_docs();
        if (idx.version() != packed_version_) pack_(idx);
        const QueryTermSet query(q.data(here()), q.numel());
        std::vector<uint64_t> bitmap(query.bits);  // 65536 bits = 128 lines of 512 bits, little-endian words
        std::vector<int32_t> topk(kTopK);
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) run_xrt_(bit, bitmap, topk);
        else run_tapa_(bit, bitmap, topk);
        // Canonical order: re-rank the hits with the index's scores.
        const float* partial = idx.data(here());
        const int32_t* terms = idx.field_data<int32_t>(1, here());
        const int64_t* ptr = idx.field_data<int64_t>(2, here());
        std::vector<std::pair<float, int32_t>> hits;
        for (int32_t d : topk) {
            if (d < 0 || static_cast<size_t>(d) >= N) continue;  // padding documents
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int64_t e = ptr[d]; e < ptr[d + 1]; ++e)
                if (query.contains(terms[e])) acc[(e - ptr[d]) % 4] += partial[e];
            hits.push_back({(acc[0] + acc[1]) + (acc[2] + acc[3]), d});
        }
        std::sort(hits.begin(), hits.end(),
                  [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        const size_t k = std::min(cfg_.top_k, hits.size());
        out.resize({k});
        for (size_t i = 0; i < k; ++i) out.data(here())[i] = hits[i].second;
    }

private:
    // ---- software simulation / fast cosim through TAPA ----
    void run_tapa_(const std::string& bit, const std::vector<uint64_t>& bits, std::vector<int32_t>& topk) {
        std::vector<ap_uint<512>> bitmap(65536 / 512, ap_uint<512>(0));  // ap_uint does not zero itself
        for (int w = 0; w < 65536 / 64; ++w)
            for (int b = 0; b < 64; ++b)
                if ((bits[w] >> b) & 1u) bitmap[w / 8][(w % 8) * 64 + b] = 1;
        std::vector<std::vector<Line>> doc(kChannels);
        for (int c = 0; c < kChannels; ++c) {
            doc[c].resize(raw_[c].size() / 16);
            for (size_t i = 0; i < doc[c].size(); ++i)
                for (int j = 0; j < 16; ++j) doc[c][i][j] = raw_[c][i * 16 + j];
        }
        std::vector<tapa::vec_t<int, 16>> ids(kTopK / 16);
        const int L = static_cast<int>(padded_), total = static_cast<int>(doc[0].size());
        if (cfg_.manual()) {
            std::vector<tapa::vec_t<int, 16>> df(65536 / 16);
            for (int t = 0; t < 65536; ++t) df[t / 16][t % 16] = df_[t];
            fpga::timed_invoke(bm25_manual_kernel::indexer_top, bit, L, total, tapa::read_only_mmap<tapa::vec_t<int, 16>>(df),
                         tapa::read_only_mmap<ap_uint<512>>(bitmap), tapa::read_only_mmap<int>(inst_),
                         tapa::read_only_mmaps<Line, kChannels>(doc), tapa::write_only_mmap<tapa::vec_t<int, 16>>(ids));
        } else {
            fpga::timed_invoke(bm25_pre_kernel::bm25_pre_top, bit, L, total, tapa::read_only_mmap<ap_uint<512>>(bitmap),
                         tapa::read_only_mmap<int>(inst_), tapa::read_only_mmaps<Line, kChannels>(doc),
                         tapa::write_only_mmap<tapa::vec_t<int, 16>>(ids));
        }
        for (int i = 0; i < kTopK; ++i) topk[i] = ids[i / 16][i % 16];
    }

    // ---- deployment: XRT with the index resident in HBM ----
    void run_xrt_(const std::string& bit, const std::vector<uint64_t>& bits, std::vector<int32_t>& topk) {
        const bool manual = cfg_.manual();
        const int a_bitmap = manual ? 3 : 2, a_inst = a_bitmap + 1, a_doc = a_inst + 1, a_topk = a_doc + kChannels;
        if (!xrt_ || xrt_version_ != packed_version_) {
            xrt_ = fpga::XrtKernel::get(bit, manual ? "indexer_top" : "bm25_pre_top");
            for (int c = 0; c < kChannels; ++c) {
                doc_bo_[c] = xrt_->buffer(a_doc + c, raw_[c].size() * 4);
                fpga::XrtKernel::upload(doc_bo_[c], raw_[c].data(), raw_[c].size() * 4);
            }
            inst_bo_ = xrt_->buffer(a_inst, inst_.size() * 4);
            fpga::XrtKernel::upload(inst_bo_, inst_.data(), inst_.size() * 4);
            bitmap_bo_ = xrt_->buffer(a_bitmap, 65536 / 8);
            topk_bo_ = xrt_->buffer(a_topk, kTopK * 4);
            if (manual) {
                df_bo_ = xrt_->buffer(2, 65536 * 4);
                fpga::XrtKernel::upload(df_bo_, df_.data(), 65536 * 4);
            }
            xrt_version_ = packed_version_;
        }
        fpga::XrtKernel::upload(bitmap_bo_, bits.data(), 65536 / 8);
        const int L = static_cast<int>(padded_), total = static_cast<int>(raw_[0].size() / 16);
        xrt::run run = manual ? xrt_->kernel()(L, total, df_bo_, bitmap_bo_, inst_bo_, doc_bo_[0], doc_bo_[1], doc_bo_[2],
                                               doc_bo_[3], topk_bo_)
                              : xrt_->kernel()(L, total, bitmap_bo_, inst_bo_, doc_bo_[0], doc_bo_[1], doc_bo_[2],
                                               doc_bo_[3], topk_bo_);
        run.wait();
        fpga::XrtKernel::download(topk_bo_, topk.data(), kTopK * 4);
    }

    /// Hardware layout: super-batches of 64 documents, channel c lane j = document 64 sb + 16 c + j,
    /// line r = each document's r-th posting (token | fp16 partial << 16, or token | count << 16).
    void pack_(const BM25Index& idx) {
        const size_t N = idx.num_docs();
        padded_ = std::max<size_t>(64, (N + 63) / 64 * 64);
        const float* partial = idx.data(here());
        const int32_t* terms = idx.field_data<int32_t>(1, here());
        const int64_t* ptr = idx.field_data<int64_t>(2, here());
        const uint8_t* counts = idx.field_data<uint8_t>(3, here());
        for (auto& ch : raw_) ch.clear();
        inst_.assign(padded_ / 64, 0);
        for (size_t sb = 0; sb < padded_ / 64; ++sb) {
            int64_t rows = 1;
            for (size_t i = 0; i < 64; ++i)
                if (sb * 64 + i < N) rows = std::max(rows, ptr[sb * 64 + i + 1] - ptr[sb * 64 + i]);
            inst_[sb] = static_cast<int>(rows);
            for (int c = 0; c < kChannels; ++c)
                for (int64_t r = 0; r < rows; ++r)
                    for (int j = 0; j < 16; ++j) {
                        const size_t d = sb * 64 + c * 16 + j;
                        uint32_t entry = 0;
                        if (d < N && r < ptr[d + 1] - ptr[d]) {
                            const int64_t e = ptr[d] + r;
                            if (terms[e] < 0 || terms[e] >= 65536)
                                throw NotImplementedError("FPGA BM25 kernels need token ids < 65536");
                            const uint32_t hi = cfg_.manual() ? counts[e] : float_to_half_bits(partial[e]);
                            entry = static_cast<uint32_t>(terms[e]) | (hi << 16);
                        }
                        raw_[c].push_back(entry);
                    }
        }
        if (cfg_.manual()) df_.assign(idx.field_data<int32_t>(4, here()), idx.field_data<int32_t>(4, here()) + 65536);
        packed_version_ = idx.version();
    }

    BM25Config cfg_;
    size_t padded_ = 0;
    std::vector<uint32_t> raw_[kChannels];  ///< [lines * 16] per channel
    std::vector<int> inst_;
    std::vector<int32_t> df_;
    uint64_t packed_version_ = ~0ull;
    std::shared_ptr<fpga::XrtKernel> xrt_;
    xrt::bo doc_bo_[kChannels], inst_bo_, bitmap_bo_, topk_bo_, df_bo_;
    uint64_t xrt_version_ = ~0ull;
};

}  // namespace

std::shared_ptr<ScoreTopK> make_fpga_bm25(std::shared_ptr<BM25Score> score, std::shared_ptr<DocTopK> topk,
                                          const BM25Config& c) {
    return std::make_shared<FpgaBM25>(std::move(score), std::move(topk), c);
}

}  // namespace rag
}  // namespace lib
}  // namespace heterollm
