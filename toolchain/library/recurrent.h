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
 * Engram (n-gram conditional memory, DeepSeek-V4.1), variant=generic
 *   PrepareMem : hash-table layout (per-head offsets and moduli)
 *   ComputeRel : 64-bit n-gram hashing of the current tokens -> table rows
 *   Retrieval  : gather and sum the hit rows                   (mode=memory)
 *   ApplyMem   : gated residual h + sigmoid(h.e / sqrt(d)) e  (mode=memory)
 *
 * Engram variant=deepseek: the GPU-FPGA deployment of kernels/deepseek_engram
 *   PrepareMem : hash-table layout of the int16 tables
 *   ComputeRel : multiplicative-xor 2-/3-gram hashing (8 + 8 heads)
 *   Retrieval  : gather the 16 head embeddings, int16 projection to the keys
 *                of every group and the shared value             (mode=memory)
 *   ApplyMem   : RMSNorm gate per group, short causal conv, residual (mode=memory)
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
    KeyProjection(size_t dk, std::vector<float> w) : dk_(dk), w_(std::move(w)) { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const MemoryBank& m, MemoryKeys& k) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const MemoryBank& m, MemoryKeys& k) override;
#endif

private:
    size_t dk_;
    std::vector<float> w_;                 ///< [D, dk]
    std::shared_ptr<DeviceBuffer> w_dev_;  ///< weights resident on the dense unit
};

class CrossAttention : public ComputeRel<MemoryKeys, SegmentQuery, MemoryAttention> {
public:
    CrossAttention() {  // reads the projected query (field 0), not the segment embeddings
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<SegmentQuery>(1);
    }

protected:
    void run_ref_kernel(const MemoryKeys& k, const SegmentQuery& q, MemoryAttention& s) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const MemoryKeys& k, const SegmentQuery& q, MemoryAttention& s) override;
#endif
};

class SoftRecall : public Retrieval<MemoryAttention, MemoryBank, NoData, RecalledMemory, RetMode::MEMORY> {
public:
    SoftRecall() { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const MemoryAttention& s, const MemoryBank& m, RecalledMemory& r) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const MemoryAttention& s, const MemoryBank& m, RecalledMemory& r) override;
#endif
};

class PrependMemory : public ApplyMem<NoData, NoData, RecalledMemory, SegmentQuery, AugmentedSegment, RetMode::MEMORY> {
public:
    PrependMemory() {  // reads the segment embeddings (field 1)
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<SegmentQuery>(2);
    }

protected:
    void run_ref_kernel(const RecalledMemory& r, const SegmentQuery& q, AugmentedSegment& out) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const RecalledMemory& r, const SegmentQuery& q, AugmentedSegment& out) override;
#endif
};

using RecallFused = Fused<CrossAttention, SoftRecall>;

#ifdef HETEROLLM_WITH_TAPA
/// Cross attention + soft recall on the U55C (kernels/hmt/hmt_recall.h; d_key 128, d_model 4096).
std::shared_ptr<RecallFused> make_fpga_hmt(std::shared_ptr<CrossAttention> attn, std::shared_ptr<SoftRecall> recall);
#endif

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

#ifdef HETEROLLM_WITH_HIP
/// out[h] = (exclusive prefix sum of rows, rows[h]) on the device (library/hip/recurrent_hip.cpp).
void hip_head_layout(const int64_t* rows, size_t H, int64_t* out);
#endif

/// (row offset, modulus) of every hash head of a table with field 1 = rows per head.
template <typename Table> class HeadLayout : public PrepareMem<Table, TableLayout> {
public:
    HeadLayout() { HETEROLLM_NATIVE_DENSE(); }

protected:
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const Table& t, TableLayout& l) override {
        const size_t H = t.field(1).numel();
        l.resize({H, 2});
        hip_head_layout(t.template field_data<int64_t>(1, this->here()), H, l.data(this->here()));
    }
#endif
    void run_ref_kernel(const Table& t, TableLayout& l) override {
        const size_t H = t.field(1).numel();
        const int64_t* rows = t.template field_data<int64_t>(1, this->here());
        l.resize({H, 2});
        int64_t* out = l.data(this->here());
        int64_t offset = 0;
        for (size_t h = 0; h < H; ++h) {
            out[h * 2] = offset;
            out[h * 2 + 1] = rows[h];
            offset += rows[h];
        }
    }
};
using LayoutBuilder = HeadLayout<EngramTable>;

class NgramHash : public ComputeRel<TableLayout, TokenWindow, NgramRows> {
public:
    NgramHash() { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const TableLayout& l, const TokenWindow& w, NgramRows& rows) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const TableLayout& l, const TokenWindow& w, NgramRows& rows) override;
#endif
};

class Gather : public Retrieval<NgramRows, EngramTable, NoData, EngramEmbedding, RetMode::MEMORY> {
public:
    Gather() { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const NgramRows& rows, const EngramTable& t, EngramEmbedding& e) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const NgramRows& rows, const EngramTable& t, EngramEmbedding& e) override;
#endif
};

class Gate : public ApplyMem<NoData, NoData, EngramEmbedding, TokenWindow, GatedHidden, RetMode::MEMORY> {
public:
    Gate() { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const EngramEmbedding& e, const TokenWindow& w, GatedHidden& out) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const EngramEmbedding& e, const TokenWindow& w, GatedHidden& out) override;
#endif
};

uint64_t ngram_hash(const int32_t* tokens, size_t pos, size_t order, uint64_t head);

// ---- variant=deepseek ----

/// int16 embedding tables of all hash heads, stacked: [T, e]; field 1 rows per head [H].
class EngramTable16 : public Memory<int16_t> {
public:
    EngramTable16() { add_typed_field<int64_t>("head_rows"); }
    std::string type_name() const override { return "EngramTable16"; }
};
/// Projected keys of every group, then the shared value: [S, (G + 1) D].
class EngramKV : public RetMemory<float> {
public:
    std::string type_name() const override { return "EngramKV"; }
};

using LayoutBuilder16 = HeadLayout<EngramTable16>;

/// The kernel's hash: shift_i = token[t - i] (pad_id before the window),
/// mix2 = (s0 m0) ^ (s1 m1), mix3 = mix2 ^ (s2 m2), both kept to 40 bits;
/// heads [0, H/2) take mix2, heads [H/2, H) mix3; row = offset + mix % modulus.
class MultXorHash : public ComputeRel<TableLayout, TokenWindow, NgramRows> {
public:
    MultXorHash(int64_t pad_id, int64_t m0, int64_t m1, int64_t m2) : pad_(pad_id), m_{m0, m1, m2} {
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<TokenWindow>(1);  // the token ids, not the hidden states
    }
    int64_t pad_id() const { return pad_; }
    int64_t mult(int i) const { return m_[i]; }

protected:
    void run_ref_kernel(const TableLayout& l, const TokenWindow& w, NgramRows& rows) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const TableLayout& l, const TokenWindow& w, NgramRows& rows) override;
#endif

private:
    int64_t pad_, m_[3];
};

/// Concatenated head embeddings x[S, H e] (int16) times W^T, W [R, H e] int16:
/// exact integer sums, returned as float [S, R].
class GatherProject : public Retrieval<NgramRows, EngramTable16, NoData, EngramKV, RetMode::MEMORY> {
public:
    GatherProject(size_t rows, std::vector<int16_t> w) : rows_(rows), w_(std::move(w)) { HETEROLLM_NATIVE_DENSE(); }
    size_t rows() const { return rows_; }
    const std::vector<int16_t>& weights() const { return w_; }

protected:
    void run_ref_kernel(const NgramRows& rows, const EngramTable16& t, EngramKV& kv) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const NgramRows& rows, const EngramTable16& t, EngramKV& kv) override;
#endif

private:
    size_t rows_;
    std::vector<int16_t> w_;
    std::shared_ptr<DeviceBuffer> w_dev_;
};

/// Per token t and group g (hidden h [S, G, D], keys k_g and value v from EngramKV):
///   gate = sigmoid(ssqrt(RMSNorm(k_g; n1_g) . RMSNorm(h_g; n2_g) / sqrt(D))), ssqrt(x) = sign(x) sqrt(max(|x|, 1e-6))
///   u_g = gate v
///   c_g = SiLU(sum_j conv[g D + d, j] RMSNorm(u_g)[t - j dil])   (causal within the window)
///   out = u_g + c_g + h_g
class GateConv : public ApplyMem<NoData, NoData, EngramKV, TokenWindow, GatedHidden, RetMode::MEMORY> {
public:
    struct Weights {
        size_t groups, hidden, conv_k = 4, dilation = 3;
        std::vector<float> norm1, norm2, conv, conv_norm;  ///< [G D], [G D], [G D, conv_k], [G D]
    };
    explicit GateConv(Weights w) : w_(std::move(w)) {  // the hidden states (field 1)
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<TokenWindow>(2);
    }

protected:
    void run_ref_kernel(const EngramKV& kv, const TokenWindow& w, GatedHidden& out) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const EngramKV& kv, const TokenWindow& w, GatedHidden& out) override;
#endif

private:
    Weights w_;
    std::shared_ptr<DeviceBuffer> dev_;  ///< norm1 | norm2 | conv | conv_norm on the dense unit
};

using HashGatherProject = Fused<MultXorHash, GatherProject>;

#ifdef HETEROLLM_WITH_TAPA
/// Hash + gather + int16 projection on the U55C (kernels/deepseek_engram/engram.h).
std::shared_ptr<HashGatherProject> make_fpga_engram(std::shared_ptr<MultXorHash> hash, std::shared_ptr<GatherProject> proj);
#endif

void register_pipeline();

}  // namespace engram
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_RECURRENT_H_
