/**
 * @file recurrent.h
 * @brief Memory pipelines that propagate retrieved memory (mode=memory).
 *
 * HMT / Titans (memory-as-context)
 *   PrepareMem : memory keys = memory embeddings x W_k
 *   ComputeRel : cross-attention probabilities softmax(K q / sqrt(d))
 *   Retrieval  : recalled memory = sum_n p_n M_n               (mode=memory)
 *   ApplyMem   : augmented segment = [recalled ; segment]      (mode=memory)
 *
 * Engram (n-gram conditional memory, DeepSeek-V4.1)
 *   PrepareMem : hash-table layout (per-head offsets and moduli)
 *   ComputeRel : 64-bit n-gram hashing of the current tokens -> table rows
 *   Retrieval  : gather and sum the hit rows                   (mode=memory)
 *   ApplyMem   : gated residual h + sigmoid(h.e / sqrt(d)) e  (mode=memory)
 */
#ifndef HETEROLLM_LIBRARY_RECURRENT_H_
#define HETEROLLM_LIBRARY_RECURRENT_H_

#include "common.h"

namespace heterollm {
namespace lib {

namespace hmt {

class MemoryBank : public Memory<float> {
public:
    std::string type_name() const override { return "MemoryBank"; }
};
class MemoryKeys : public MemoryIndex<float> {
public:
    std::string type_name() const override { return "MemoryKeys"; }
};
/// q [d_k] (projected next segment) and field 1 segment embeddings [S, d].
class SegmentQuery : public InputQuery<float> {
public:
    SegmentQuery() { add_typed_field<float>("segment"); }
    std::string type_name() const override { return "SegmentQuery"; }
};
class MemoryAttention : public Score<float> {
public:
    std::string type_name() const override { return "MemoryAttention"; }
};
class RecalledMemory : public RetMemory<float> {
public:
    std::string type_name() const override { return "RecalledMemory"; }
};
class AugmentedSegment : public Output<float> {
public:
    std::string type_name() const override { return "AugmentedSegment"; }
};

class KeyProjection : public PrepareMem<MemoryBank, MemoryKeys> {
public:
    KeyProjection(size_t dk, std::vector<float> w) : dk_(dk), w_(std::move(w)) {}

protected:
    void run_ref_kernel(const MemoryBank& m, MemoryKeys& k) override;

private:
    size_t dk_;
    std::vector<float> w_;
};

class CrossAttention : public ComputeRel<MemoryKeys, SegmentQuery, MemoryAttention> {
protected:
    void run_ref_kernel(const MemoryKeys& k, const SegmentQuery& q, MemoryAttention& s) override;
};

class SoftRecall : public Retrieval<MemoryAttention, MemoryBank, NoData, RecalledMemory, RetMode::MEMORY> {
protected:
    void run_ref_kernel(const MemoryAttention& s, const MemoryBank& m, RecalledMemory& r) override;
};

class PrependMemory : public ApplyMem<NoData, NoData, RecalledMemory, SegmentQuery, AugmentedSegment, RetMode::MEMORY> {
protected:
    void run_ref_kernel(const RecalledMemory& r, const SegmentQuery& q, AugmentedSegment& out) override;
};

void register_pipeline();

}  // namespace hmt

namespace engram {

/// Embedding table [T, d] with field 1 rows per hash head [H].
class EngramTable : public Memory<float> {
public:
    EngramTable() { add_typed_field<int64_t>("head_rows"); }
    std::string type_name() const override { return "EngramTable"; }
};
/// [H, 2] = (row offset, modulus) of every hash head.
class TableLayout : public MemoryIndex<int64_t> {
public:
    std::string type_name() const override { return "TableLayout"; }
};
/// tokens [S] and field 1 hidden states [S, d].
class TokenWindow : public InputQuery<int32_t> {
public:
    TokenWindow() { add_typed_field<float>("hidden"); }
    std::string type_name() const override { return "TokenWindow"; }
};
/// Table row hit by each (position, head): [S, H].
class NgramRows : public Score<int64_t> {
public:
    std::string type_name() const override { return "NgramRows"; }
};
class EngramEmbedding : public RetMemory<float> {
public:
    std::string type_name() const override { return "EngramEmbedding"; }
};
class GatedHidden : public Output<float> {
public:
    std::string type_name() const override { return "GatedHidden"; }
};

class LayoutBuilder : public PrepareMem<EngramTable, TableLayout> {
protected:
    void run_ref_kernel(const EngramTable& t, TableLayout& l) override;
};

class NgramHash : public ComputeRel<TableLayout, TokenWindow, NgramRows> {
protected:
    void run_ref_kernel(const TableLayout& l, const TokenWindow& w, NgramRows& rows) override;
};

class Gather : public Retrieval<NgramRows, EngramTable, NoData, EngramEmbedding, RetMode::MEMORY> {
protected:
    void run_ref_kernel(const NgramRows& rows, const EngramTable& t, EngramEmbedding& e) override;
};

class Gate : public ApplyMem<NoData, NoData, EngramEmbedding, TokenWindow, GatedHidden, RetMode::MEMORY> {
protected:
    void run_ref_kernel(const EngramEmbedding& e, const TokenWindow& w, GatedHidden& out) override;
};

uint64_t ngram_hash(const int32_t* tokens, size_t pos, size_t order, uint64_t head);
void register_pipeline();

}  // namespace engram
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_RECURRENT_H_
