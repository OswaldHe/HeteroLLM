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

/// Per-page [min; max] key vectors: [n_pages, 2, D].
class PageMinMax : public MemoryIndex<float> {
public:
    std::string type_name() const override { return "PageMinMax"; }
};
class PageScore : public Score<float> {
public:
    std::string type_name() const override { return "PageScore"; }
};

class PageIndexBuilder : public PrepareMem<KVCache, PageMinMax> {
public:
    explicit PageIndexBuilder(size_t page) : page_(page) {}

protected:
    void run_ref_kernel(const KVCache& kv, PageMinMax& idx) override;

private:
    size_t page_;
};

class MinMaxScore : public ComputeRel<PageMinMax, AttnQuery, PageScore> {
protected:
    void run_ref_kernel(const PageMinMax& idx, const AttnQuery& q, PageScore& s) override;
};

void register_pipeline();

}  // namespace lserve

namespace seer {

/// Gate key per block: [n_blocks, d_gate].
class GateKeys : public MemoryIndex<float> {
public:
    std::string type_name() const override { return "GateKeys"; }
};
/// Query q [D] plus field 1 q_gate [d_gate] (projected by the prologue on the dense unit).
class SeerQuery : public InputQuery<float> {
public:
    SeerQuery() { add_typed_field<float>("q_gate"); }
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
    GateKeyBuilder(size_t block, size_t d_gate, std::vector<float> w) : block_(block), d_gate_(d_gate), w_(std::move(w)) {}

protected:
    void run_ref_kernel(const KVCache& kv, GateKeys& g) override;

private:
    size_t block_, d_gate_;
    std::vector<float> w_;  ///< [D, d_gate]
};

class GateScore : public ComputeRel<GateKeys, SeerQuery, BlockScore> {
protected:
    void run_ref_kernel(const GateKeys& g, const SeerQuery& q, BlockScore& s) override;
};

class BlockAttention : public ApplyMem<KVCache, BlockIds, NoData, SeerQuery, SeerOutput, RetMode::INDEX> {
public:
    explicit BlockAttention(size_t block) : block_(block) {}

protected:
    void run_ref_kernel(const KVCache& kv, const BlockIds& ids, const SeerQuery& q, SeerOutput& out) override;

private:
    size_t block_;
};

void register_pipelines();

}  // namespace seer
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_SPARSE_ATTENTION_H_
