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
    uint64_t seed = 0;
    static Config from(const runtime::Params& p);
};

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
    explicit LightningIndexer(const Config& c) : cfg_(c) { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const KeyIndex& idx, const Query& q, IndexScore& s) override;
#ifdef HETEROLLM_WITH_HIP
    /// Exact. Packed int16 dot products with int32 accumulators when
    /// max|q| max|k| d_index < 2^31 rules out overflow, 64-bit accumulators otherwise.
    void run_dense_kernel(const KeyIndex& idx, const Query& q, IndexScore& s) override;
#endif

private:
    Config cfg_;
#ifdef HETEROLLM_WITH_HIP
    uint64_t kmax_version_ = ~0ull;
    int kmax_ = 0;  ///< max |k| of the key index version kmax_version_
#endif
};

using TopK = TopKRetrieval<IndexScore, TopKIds>;

class SparseLatentAttention : public ApplyMem<LatentKV, TopKIds, NoData, Query, AttnOut, RetMode::INDEX> {
public:
    explicit SparseLatentAttention(const Config& c) : cfg_(c) { HETEROLLM_NATIVE_DENSE(); }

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
