/**
 * @file sparse_attention.h
 * @brief Page/block-level sparse attention pipelines: LServe and SeerAttention-R.
 *
 * LServe          PrepareMem: per-page min/max key vectors
 *                 ComputeRel: page upper bound sum_d max(q_d min_d, q_d max_d)
 *                 Retrieval : top-k pages            ApplyMem: block-sparse attention
 * SeerAttention-R PrepareMem: block average pooling + linear projection (gate keys)
 *                 ComputeRel: softmax(q_gate . k_gate / sqrt(d))
 *                 Retrieval : top-k blocks (seer_topk) or threshold (seer_threshold)
 *                 ApplyMem  : block-sparse attention
 * Replacing TopKRetrieval with ThresholdRetrieval only swaps one stage.
 */
#ifndef HETEROLLM_LIBRARY_SPARSE_ATTENTION_H_
#define HETEROLLM_LIBRARY_SPARSE_ATTENTION_H_

#include "common.h"

namespace heterollm {
namespace lib {

namespace lserve {

/// Per-page [min; max] key vectors, int16 (keys x index_scale, rounded): [n_pages, 2, D].
class PageMinMax : public MemoryIndex<int16_t> {
public:
    std::string type_name() const override { return "PageMinMax"; }
};
class PageScore : public Score<float> {
public:
    std::string type_name() const override { return "PageScore"; }
};

class PageIndexBuilder : public PrepareMem<KVCache, PageMinMax> {
public:
    PageIndexBuilder(size_t page, float scale) : page_(page), scale_(scale) { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const KVCache& kv, PageMinMax& idx) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const KVCache& kv, PageMinMax& idx) override;
#endif

private:
    size_t page_;
    float scale_;
};

/// LServe page bound sum_d max(q_d min_d, q_d max_d) on int16 data (exact int64), as float.
/// precision=int8: the query and each page's [min; max] scaled by a power of two into int8
/// (int8_shift: sq, s_p), bound8 = sum_d max(q8_d min8_d, q8_d max8_d) (exact), score =
/// ldexp(float(bound8), s_p - sq) (the U55C int8 kernel, pages resident on chip).
class MinMaxScore : public ComputeRel<PageMinMax, AttnQuery, PageScore> {
public:
    explicit MinMaxScore(bool int8 = false) : int8_(int8) {  // the int16 query (field 1)
        if (!int8) HETEROLLM_NATIVE_DENSE();  // the GPU kernel computes the int16 bound
        declare_input_fields<AttnQuery>(2);
    }
    bool int8() const { return int8_; }

protected:
    void run_ref_kernel(const PageMinMax& idx, const AttnQuery& q, PageScore& s) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const PageMinMax& idx, const AttnQuery& q, PageScore& s) override;
#endif

private:
    bool int8_;
};

using PageTopK = TopKRetrieval<PageScore, BlockIds>;
using BoundTopK = Fused<MinMaxScore, PageTopK>;

// ---- variant=maxdot: the semantics of the manual-deployment kernel
// (kernels/lserve/indexer_lserve_long.h): int16 keys, pages of 8 tokens,
// page score = max over the page's tokens of the int16 q.k dot product. ----

/// int16 keys (keys x index_scale, rounded): [L, D].
class PageKeys : public MemoryIndex<int16_t> {
public:
    std::string type_name() const override { return "PageKeys"; }
};

class KeyQuantizer : public PrepareMem<KVCache, PageKeys> {
public:
    explicit KeyQuantizer(float scale) : scale_(scale) { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const KVCache& kv, PageKeys& k) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const KVCache& kv, PageKeys& k) override;
#endif

private:
    float scale_;
};

class PageMaxDot : public ComputeRel<PageKeys, AttnQuery, PageScore> {
public:
    static constexpr size_t kPage = 8;
    PageMaxDot() {  // the int16 query (field 1)
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<AttnQuery>(2);
    }

protected:
    void run_ref_kernel(const PageKeys& k, const AttnQuery& q, PageScore& s) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const PageKeys& k, const AttnQuery& q, PageScore& s) override;
#endif
};

using MaxDotTopK = Fused<PageMaxDot, PageTopK>;

#ifdef HETEROLLM_WITH_TAPA
/// Page bound + top-k on the U55C (kernels/lserve/lserve_bound.h).
std::shared_ptr<BoundTopK> make_fpga_lserve(std::shared_ptr<MinMaxScore> score, std::shared_ptr<PageTopK> topk,
                                            size_t top_k);
/// Max-dot pages + top-k on the U55C (kernels/lserve/indexer_lserve_long.h, manual deployment).
std::shared_ptr<MaxDotTopK> make_fpga_lserve_maxdot(std::shared_ptr<PageMaxDot> score, std::shared_ptr<PageTopK> topk,
                                                    size_t top_k);
#endif

void register_pipeline();

}  // namespace lserve

namespace seer {

/// Gate key per block: [n_blocks, d_gate].
class GateKeys : public MemoryIndex<float> {
public:
    std::string type_name() const override { return "GateKeys"; }
};
/// q [D], field 1 q_gate [d_gate] (projected by the prologue on the dense unit),
/// field 2 q_gate_index: q_gate quantized to int16 (variant=int).
class SeerQuery : public InputQuery<float> {
public:
    SeerQuery() {
        add_typed_field<float>("q_gate");
        add_typed_field<int16_t>("q_gate_index");
    }
    std::string type_name() const override { return "SeerQuery"; }
};
class BlockScore : public Score<float> {
public:
    std::string type_name() const override { return "BlockScore"; }
};
class SeerOutput : public Output<float> {
public:
    std::string type_name() const override { return "SeerOutput"; }
};

class GateKeyBuilder : public PrepareMem<KVCache, GateKeys> {
public:
    GateKeyBuilder(size_t block, size_t d_gate, std::vector<float> w) : block_(block), d_gate_(d_gate), w_(std::move(w)) {
        HETEROLLM_NATIVE_DENSE();
    }

protected:
    void run_ref_kernel(const KVCache& kv, GateKeys& g) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const KVCache& kv, GateKeys& g) override;
#endif

private:
    size_t block_, d_gate_;
    std::vector<float> w_;                 ///< [D, d_gate]
    std::shared_ptr<DeviceBuffer> w_dev_;  ///< weights resident on the dense unit
};

class GateScore : public ComputeRel<GateKeys, SeerQuery, BlockScore> {
public:
    GateScore() {  // the gate query (field 1)
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<SeerQuery>(2);
    }

protected:
    void run_ref_kernel(const GateKeys& g, const SeerQuery& q, BlockScore& s) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const GateKeys& g, const SeerQuery& q, BlockScore& s) override;
#endif
};

class BlockAttention : public ApplyMem<KVCache, BlockIds, NoData, SeerQuery, SeerOutput, RetMode::INDEX> {
public:
    explicit BlockAttention(size_t block) : block_(block) {  // the attention query (field 0)
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<SeerQuery>(1);
    }

protected:
    void run_ref_kernel(const KVCache& kv, const BlockIds& ids, const SeerQuery& q, SeerOutput& out) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const KVCache& kv, const BlockIds& ids, const SeerQuery& q, SeerOutput& out) override {
        out.resize({kv.head_dim()});
        hip_block_attention(q.data(here()), kv.data(here()), kv.field_data<float>(1, here()), kv.length(),
                            kv.head_dim(), ids.data(here()), ids.numel(), block_, out.data(here()));
    }
#endif

private:
    size_t block_;
};

// ---- variant=int: the semantics of the manual-deployment kernels
// (kernels/seerattention): int16 gate keys, raw int16 dot-product scores (no
// softmax), threshold "score > T" (seer_threshold) or top-k (seer_topk). ----

/// Gate keys quantized to int16 (x index_scale): [n_blocks, d_gate].
class GateKeys16 : public MemoryIndex<int16_t> {
public:
    std::string type_name() const override { return "GateKeys16"; }
};

class GateKeyQuantizer : public PrepareMem<KVCache, GateKeys16> {
public:
    GateKeyQuantizer(size_t block, size_t d_gate, std::vector<float> w, float scale)
        : block_(block), d_gate_(d_gate), w_(std::move(w)), scale_(scale) {
        HETEROLLM_NATIVE_DENSE();
    }

protected:
    void run_ref_kernel(const KVCache& kv, GateKeys16& g) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const KVCache& kv, GateKeys16& g) override;
#endif

private:
    size_t block_, d_gate_;
    std::vector<float> w_;
    float scale_;
    std::shared_ptr<DeviceBuffer> w_dev_;
};

/// Raw int16 dot product of q_gate_index with every gate key (exact; as float).
class GateIntScore : public ComputeRel<GateKeys16, SeerQuery, BlockScore> {
public:
    GateIntScore() {  // the int16 gate query (field 2)
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<SeerQuery>(4);
    }

protected:
    void run_ref_kernel(const GateKeys16& g, const SeerQuery& q, BlockScore& s) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const GateKeys16& g, const SeerQuery& q, BlockScore& s) override;
#endif
};

using IntTopK = TopKRetrieval<BlockScore, BlockIds>;
using IntThreshold = ThresholdRetrieval<BlockScore, BlockIds>;
using IntScoreTopK = Fused<GateIntScore, IntTopK>;
using IntScoreThreshold = Fused<GateIntScore, IntThreshold>;

#ifdef HETEROLLM_WITH_TAPA
/// kernels/seerattention/seer_hl.h (HeteroLLM: resident keys, exact top-k / threshold);
/// the default indexer="fpga" kernels of variant="int".
std::shared_ptr<IntScoreTopK> make_fpga_seer_topk_hl(std::shared_ptr<GateIntScore> s, std::shared_ptr<IntTopK> r, size_t k);
std::shared_ptr<IntScoreThreshold> make_fpga_seer_threshold_hl(std::shared_ptr<GateIntScore> s,
                                                               std::shared_ptr<IntThreshold> r, int threshold);
/// Manual-deployment kernels (fpga_kernel="manual"):
/// kernels/seerattention/indexer_seer_token_budget.h (top-64 gate keys).
std::shared_ptr<IntScoreTopK> make_fpga_seer_topk(std::shared_ptr<GateIntScore> s, std::shared_ptr<IntTopK> r, size_t k);
/// kernels/seerattention/indexer_seer_threshold.h (score > threshold bitmaps).
std::shared_ptr<IntScoreThreshold> make_fpga_seer_threshold(std::shared_ptr<GateIntScore> s,
                                                            std::shared_ptr<IntThreshold> r, int threshold);
#endif

void register_pipelines();

}  // namespace seer
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_SPARSE_ATTENTION_H_
