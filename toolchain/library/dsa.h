/**
 * @file dsa.h
 * @brief DeepSeek Sparse Attention (DSA) as a Memory Processing Pipeline.
 *
 *   PrepareMem : key index vectors = int16(RoPE(c_kv W_idx))          (dense in the paper's mapping)
 *   ComputeRel : lightning indexer s[l] = sum_h w_h ReLU(q_h . k_l)     (dataflow)
 *   Retrieval  : top-k token ids (mode=index)                          (dataflow)
 *   ApplyMem   : sparse latent attention over the selected c_kv rows   (dense)
 *
 * Shapes carry a batch dimension B (one KV cache per request).
 */
#ifndef HETEROLLM_LIBRARY_DSA_H_
#define HETEROLLM_LIBRARY_DSA_H_

#include "common.h"
#include <string>

#include <algorithm>
#include <cstdlib>
#include <cmath>

namespace heterollm {
namespace lib {
namespace dsa {

struct Config {
    size_t d_latent = 512;    ///< latent KV width (c_kv)
    size_t d_index = 128;     ///< key index width (even: RoPE rotates pairs)
    size_t index_heads = 64;  ///< lightning-indexer heads
    size_t heads = 16;        ///< attention heads
    size_t top_k = 2048;
    float index_scale = 64.0f;  ///< int16 quantization scale of key index vectors / index queries
    /// Lightning-indexer precision: "int16" (q, k as int16, float head sum in head order) or
    /// "int8" (q, k scaled per vector by a power of two into int8, exact fixed-point head sum;
    /// see int8_shift / int8_weights; the U55C int8 indexer).
    std::string precision = "int16";
    uint64_t seed = 0;
    static Config from(const runtime::Params& p);
    bool int8() const { return precision == "int8"; }
};

/// precision=int8: the shift s of a vector v (int16): the smallest s >= 0 with every
/// v >> s (arithmetic) in [-128, 127]; v8 = v >> s.
inline int int8_shift(const int16_t* v, size_t n) {
    int m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::abs(static_cast<int>(v[i])));
    int s = 0;
    while ((m >> s) > 127) ++s;
    return s;
}
inline void int8_quantize(const int16_t* v, size_t n, int s, int8_t* out) {
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int8_t>(v[i] >> s);
}
/// Fixed-point head weights W_h = round(w_h 2^(sq_h + F)) with F (returned, in [-30, 60]) the
/// largest that keeps every |W_h| below 2^23. Scores are then
/// ldexp(float(sum_h W_h max(q8_h . k8_t, 0)), s_t - F).
inline int int8_weights(const float* w, const int* sq, size_t H, int32_t* W) {
    double m = 0.0;
    for (size_t h = 0; h < H; ++h) m = std::max(m, std::fabs(std::ldexp(static_cast<double>(w[h]), sq[h])));
    int F = 60;
    if (m > 0.0) {
        int e = 0;
        std::frexp(m, &e);  // m < 2^e
        F = std::min(60, std::max(-30, 23 - e));
    }
    for (size_t h = 0; h < H; ++h)
        W[h] = static_cast<int32_t>(std::llround(std::ldexp(static_cast<double>(w[h]), sq[h] + F)));
    return F;
}

/// Latent KV cache c_kv [B, L, d_latent].
class LatentKV : public Memory<float> {
public:
    std::string type_name() const override { return "LatentKV"; }
};

/// Lightweight key index vectors [B, L, d_index], int16 as in the FPGA indexer.
class KeyIndex : public MemoryIndex<int16_t> {
public:
    std::string type_name() const override { return "KeyIndex"; }
    void check_format() const override {
        if (shape().size() == 3 && dim(2) % 2 != 0)
            throw FormatError("KeyIndex width must be even (RoPE rotates dimension pairs)");
    }
};

/// Query: q_index (int16) [B, H_I, d_index], field 1 w_index [B, H_I], field 2 q_attn [B, H, d_latent].
class Query : public InputQuery<int16_t> {
public:
    Query() {
        add_typed_field<float>("w_index");
        add_typed_field<float>("q_attn");
    }
    std::string type_name() const override { return "DSAQuery"; }
};

class IndexScore : public Score<float> {
public:
    std::string type_name() const override { return "IndexScore"; }
};

class TopKIds : public RetIndex<int32_t> {
public:
    std::string type_name() const override { return "TopKIds"; }
};

/// Attention output [B, H, d_latent].
class AttnOut : public Output<float> {
public:
    std::string type_name() const override { return "DSAOutput"; }
};

// Native dense kernels (library/hip/dsa_hip.cpp) are compiled in with HIP=1.
class IndexKeyProjection : public PrepareMem<LatentKV, KeyIndex> {
public:
    explicit IndexKeyProjection(const Config& c, std::vector<float> w) : cfg_(c), w_(std::move(w)) {
        HETEROLLM_NATIVE_DENSE();
    }

protected:
    void run_ref_kernel(const LatentKV& kv, KeyIndex& idx) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const LatentKV& kv, KeyIndex& idx) override;
#endif

private:
    Config cfg_;
    std::vector<float> w_;                 ///< [d_latent, d_index]
    std::shared_ptr<DeviceBuffer> w_dev_;  ///< weights resident on the dense unit
};

class LightningIndexer : public ComputeRel<KeyIndex, Query, IndexScore> {
public:
    explicit LightningIndexer(const Config& c) : cfg_(c) {  // q_index and w_index (fields 0, 1)
        if (!c.int8()) HETEROLLM_NATIVE_DENSE();  // the GPU indexer computes the int16 definition
        declare_input_fields<Query>(3);
    }

protected:
    void run_ref_kernel(const KeyIndex& idx, const Query& q, IndexScore& s) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const KeyIndex& idx, const Query& q, IndexScore& s) override;
#endif

private:
    Config cfg_;
};

using TopK = TopKRetrieval<IndexScore, TopKIds>;

class SparseLatentAttention : public ApplyMem<LatentKV, TopKIds, NoData, Query, AttnOut, RetMode::INDEX> {
public:
    explicit SparseLatentAttention(const Config& c) : cfg_(c) {  // q_attn (field 2)
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<Query>(4);
    }

protected:
    void run_ref_kernel(const LatentKV& kv, const TopKIds& ids, const Query& q, AttnOut& out) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const LatentKV& kv, const TopKIds& ids, const Query& q, AttnOut& out) override;
#endif

private:
    Config cfg_;
};

using IndexerTopK = Fused<LightningIndexer, TopK>;

#ifdef HETEROLLM_WITH_TAPA
/// Fused ComputeRel+Retrieval on the FPGA indexer (kernels/dsa_indexer, library/fpga/dsa_fpga.cpp).
std::shared_ptr<IndexerTopK> make_fpga_indexer(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk,
                                               const Config& c);
#endif

Pipeline make(const runtime::Params& p);
void register_pipeline();

}  // namespace dsa
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_DSA_H_
