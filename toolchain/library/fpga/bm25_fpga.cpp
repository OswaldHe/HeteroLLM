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
constexpr int kManualChannels = 4;                               // kernels/bm25/indexer_bm25.h
constexpr int kPreChannels = bm25_pre_kernel::BM25P_CHANNELS;    // kernels/bm25/indexer_bm25_pre.h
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
        if (idx.version() != packed_version_ && idx.changed_from(packed_version_) == DataBase::kUnchanged) {
            if (xrt_version_ == packed_version_) xrt_version_ = idx.version();  // same index: still resident
            packed_version_ = idx.version();
        }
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
        for (int32_t slot : topk) {
            if (slot < 0 || static_cast<size_t>(slot) >= N) continue;  // padding documents
            const int32_t d = perm_[slot];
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
        for (int w = 0; w < 65536 / 64; ++w)  // only the query's few nonzero words (wide range writes are slow)
            if (bits[w]) bitmap[w / 8]((w % 8) * 64 + 63, (w % 8) * 64) = bits[w];
        std::vector<tapa::vec_t<int, 16>> ids(kTopK / 16);
        const int L = static_cast<int>(padded_), total = static_cast<int>(raw_[0].size() / 16);
        if (cfg_.manual()) {
            static_assert(kManualChannels == 4, "manual kernel layout");
            static_assert(sizeof(tapa::vec_t<int, 16>) == 64, "packed int lines");
            fpga::timed_invoke(bm25_manual_kernel::indexer_top, bit, L, total,
                         tapa::read_only_mmap<tapa::vec_t<int, 16>>(reinterpret_cast<tapa::vec_t<int, 16>*>(df_.data()), 65536 / 16),
                         tapa::read_only_mmap<ap_uint<512>>(bitmap), tapa::read_only_mmap<int>(inst_),
                         fpga::line_views<Line, kManualChannels>(raw_), tapa::write_only_mmap<tapa::vec_t<int, 16>>(ids));
        } else {
            fpga::timed_invoke(bm25_pre_kernel::bm25_pre_top, bit, L, total, tapa::read_only_mmap<ap_uint<512>>(bitmap),
                         tapa::read_only_mmap<int>(inst_), fpga::line_views<Line, kPreChannels>(raw_),
                         tapa::write_only_mmap<tapa::vec_t<int, 16>>(ids));
        }
        for (int i = 0; i < kTopK; ++i) topk[i] = ids[i / 16][i % 16];
    }

    // ---- deployment: XRT with the index resident in HBM ----
    void run_xrt_(const std::string& bit, const std::vector<uint64_t>& bits, std::vector<int32_t>& topk) {
        const bool manual = cfg_.manual();
        const int C = channels();
        const int a_bitmap = manual ? 3 : 2, a_inst = a_bitmap + 1, a_doc = a_inst + 1, a_topk = a_doc + C;
        if (!xrt_ || xrt_version_ != packed_version_) {
            xrt_ = fpga::XrtKernel::get(bit, manual ? "indexer_top" : "bm25_pre_top");
            doc_bo_.resize(C);
            for (int c = 0; c < C; ++c) {
                doc_bo_[c] = xrt_->buffer(a_doc + c, raw_[c].size() * 4);
                fpga::XrtKernel::upload(doc_bo_[c], raw_[c].data(), raw_[c].size() * 4);
            }
            inst_bo_ = xrt_->buffer(a_inst, inst_.size() * 4);
            fpga::XrtKernel::upload(inst_bo_, inst_.data(), inst_.size() * 4);
            bitmap_ = xrt_->mapped_buffer(a_bitmap, 65536 / 8);
            topk_ = xrt_->mapped_buffer(a_topk, kTopK * 4);
            if (manual) {
                df_bo_ = xrt_->buffer(2, 65536 * 4);
                fpga::XrtKernel::upload(df_bo_, df_.data(), 65536 * 4);
            }
            run_ = xrt::run(xrt_->kernel());  // arguments fixed per index version
            run_.set_arg(0, static_cast<int>(padded_));
            run_.set_arg(1, static_cast<int>(raw_[0].size() / 16));
            if (manual) run_.set_arg(2, df_bo_);
            run_.set_arg(a_bitmap, bitmap_.bo);
            run_.set_arg(a_inst, inst_bo_);
            for (int c = 0; c < C; ++c) run_.set_arg(a_doc + c, doc_bo_[c]);
            run_.set_arg(a_topk, topk_.bo);
            xrt_version_ = packed_version_;
        }
        bitmap_.write(bits.data(), 65536 / 8);
        run_.start();
        run_.wait();
        topk_.read(topk.data(), kTopK * 4);
    }

    int channels() const { return cfg_.manual() ? kManualChannels : kPreChannels; }

    /// Hardware layout: super-batches of 16 x channels slots, channel c lane j = slot sb * 16C + 16 c + j,
    /// line r = each slot's r-th posting (token | fp16 partial << 16, or token | count << 16). Slots hold
    /// documents in perm_ order: by decreasing length for the precomputed kernel (little padding per
    /// super-batch), identity for the manual kernel (its scoring depends on document id mod 16).
    void pack_(const BM25Index& idx) {
        const size_t N = idx.num_docs();
        const size_t C = static_cast<size_t>(channels()), SB = 16 * C;
        padded_ = std::max<size_t>(SB, (N + SB - 1) / SB * SB);
        const float* partial = idx.data(here());
        const int32_t* terms = idx.field_data<int32_t>(1, here());
        const int64_t* ptr = idx.field_data<int64_t>(2, here());
        const uint8_t* counts = idx.field_data<uint8_t>(3, here());
        perm_.resize(N);
        for (size_t d = 0; d < N; ++d) perm_[d] = static_cast<int32_t>(d);
        if (!cfg_.manual())
            std::stable_sort(perm_.begin(), perm_.end(),
                             [&](int32_t a, int32_t b) { return ptr[a + 1] - ptr[a] > ptr[b + 1] - ptr[b]; });
        raw_.assign(C, {});
        inst_.assign(padded_ / SB, 0);
        for (size_t sb = 0; sb < padded_ / SB; ++sb) {
            int64_t rows = 1;
            for (size_t i = 0; i < SB; ++i)
                if (sb * SB + i < N) rows = std::max(rows, ptr[perm_[sb * SB + i] + 1] - ptr[perm_[sb * SB + i]]);
            inst_[sb] = static_cast<int>(rows);
            for (size_t c = 0; c < C; ++c)
                for (int64_t r = 0; r < rows; ++r)
                    for (int j = 0; j < 16; ++j) {
                        const size_t slot = sb * SB + c * 16 + j;
                        uint32_t entry = 0;
                        if (slot < N && r < ptr[perm_[slot] + 1] - ptr[perm_[slot]]) {
                            const int64_t e = ptr[perm_[slot]] + r;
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
    std::vector<std::vector<uint32_t>> raw_;  ///< [channel][lines * 16]
    std::vector<int32_t> perm_;              ///< slot -> document
    std::vector<int> inst_;
    std::vector<int32_t> df_;
    uint64_t packed_version_ = ~0ull;
    std::shared_ptr<fpga::XrtKernel> xrt_;
    std::vector<xrt::bo> doc_bo_;
    xrt::bo inst_bo_, df_bo_;
    fpga::XrtKernel::Mapped bitmap_, topk_;
    xrt::run run_;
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
