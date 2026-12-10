/**
 * @file common.h
 * @brief Reusable stages and reference helpers of the HeteroLLM kernel library.
 *
 * Reference helpers (ref_*) and run_ref_kernel bodies live in .cpp files so
 * that tools/inject_counters.py can instrument them for performance counting.
 * Style rules for injectable code: one statement per line, braces around loop
 * bodies, no while loops, index arithmetic inside [] (it is not counted).
 */
#ifndef HETEROLLM_LIBRARY_COMMON_H_
#define HETEROLLM_LIBRARY_COMMON_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "heterollm/heterollm.h"
#include "heterollm/runtime/registry.h"

namespace heterollm {
namespace lib {

// ---- int8 with power-of-two scales (precision=int8 variants of the indexers) ----
/// The shift s of an int16 vector: the smallest s >= 0 with every v >> s (arithmetic) in
/// [-128, 127]; v8 = max(v >> s, -127) (symmetric: a pair of int8 packed 19 bits apart
/// then fits a DSP's 27-bit operand).
inline int int8_shift(const int16_t* v, size_t n) {
    int m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::abs(static_cast<int>(v[i])));
    int s = 0;
    while ((m >> s) > 127) ++s;
    return s;
}
inline void int8_quantize(const int16_t* v, size_t n, int s, int8_t* out) {
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int8_t>(std::max(v[i] >> s, -127));
}

// ---- instrumented reference helpers (common.cpp) ---------------------------

/// Indices of the k largest scores, sorted by descending score (ties: lower index first).
void ref_topk(const float* score, size_t n, size_t k, int32_t* out);
/// Indices with score >= threshold, ascending; returns how many were written.
size_t ref_threshold(const float* score, size_t n, float threshold, int32_t* out);
void ref_softmax(float* x, size_t n);
/// Softmax attention of one query over `nrows` rows (row ids) of keys/values [*, d].
void ref_attend_rows(const float* q, const float* keys, const float* values, size_t d, const int32_t* rows,
                     size_t nrows, float* out);
/// Rows covered by the selected blocks, clipped to [0, len).
std::vector<int32_t> block_rows(const int32_t* blocks, size_t nblocks, size_t block_size, size_t len);

// ---- fp16 storage ---------------------------------------------------------------

/// fp32 -> fp16 bits, round to nearest even; values below the smallest normal
/// fp16 (and fp16 subnormals) flush to zero, as in the FPGA kernels.
inline uint16_t float_to_half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp <= 0) return static_cast<uint16_t>(sign);
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    const uint32_t rest = man & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;  // may carry into the exponent (correct)
    if (h >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | h);
}
/// fp16 bits -> fp32 (subnormals flushed to zero).
inline float half_bits_to_float(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t x = sign;
    if (exp == 31) x |= 0x7F800000u | (man << 13);
    else if (exp != 0) x |= ((exp + 112) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// ---- synthetic data ---------------------------------------------------------

inline std::vector<float> random_floats(size_t n, uint64_t seed, float lo = -1.f, float hi = 1.f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = u(rng);
    return v;
}

inline int64_t env_get(const runtime::Env& env, const std::string& k, int64_t def) {
    auto it = env.find(k);
    return it == env.end() ? def : it->second;
}

// ---- native kernels -------------------------------------------------------------

#ifdef HETEROLLM_WITH_HIP
/// Declares the stage's dense (HIP) kernel native; no-op without HIP=1.
#define HETEROLLM_NATIVE_DENSE() this->declare_native({::heterollm::Location::DENSE})
/// Stable top-k of each row of a device float matrix [B, N] (library/hip/dsa_hip.cpp).
void hip_topk_f32(const float* score, size_t B, size_t N, size_t K, int32_t* out);
/// Ascending indices i with score[i] >= threshold, as a device scratch pointer; returns the count.
size_t hip_threshold_f32(const float* score, size_t n, float threshold, const int32_t** selected);
/// Device-to-device copy.
void hip_copy(void* dst, const void* src, size_t bytes);
/// Softmax attention of q [D] over the rows of the selected blocks (library/hip/sparse_hip.cpp).
void hip_block_attention(const float* q, const float* keys, const float* values, size_t len, size_t d,
                         const int32_t* blocks, size_t nblocks, size_t block_size, float* out);
#else
#define HETEROLLM_NATIVE_DENSE() ((void)0)
#endif

// ---- reusable stages ----------------------------------------------------------

/// Top-k retrieval (mode=index) over Score [N] or [B, N] -> RetIndex [k] or [B, k].
template <typename ScoreT, typename IndexT>
class TopKRetrieval : public Retrieval<ScoreT, NoData, IndexT, NoData, RetMode::INDEX> {
public:
    explicit TopKRetrieval(size_t k, std::string name = "retrieval")
        : Retrieval<ScoreT, NoData, IndexT, NoData, RetMode::INDEX>(std::move(name)), k_(k) {
        if constexpr (kFloatTopK) HETEROLLM_NATIVE_DENSE();
    }
    size_t k() const { return k_; }

protected:
    static constexpr bool kFloatTopK = std::is_same_v<typename ScoreT::value_type, float> &&
                                       std::is_same_v<typename IndexT::value_type, int32_t>;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const ScoreT& s, IndexT& idx) override {
        if constexpr (kFloatTopK) {
            const bool batched = s.shape().size() == 2;
            const size_t B = batched ? s.dim(0) : 1, N = s.shape().back(), kk = std::min(k_, N);
            idx.resize(batched ? std::vector<size_t>{B, kk} : std::vector<size_t>{kk});
            hip_topk_f32(s.data(this->here()), B, N, kk, idx.data(this->here()));
        }
    }
#endif

    void run_ref_kernel(const ScoreT& s, IndexT& idx) override {
        const bool batched = s.shape().size() == 2;
        const size_t B = batched ? s.dim(0) : 1;
        const size_t N = s.shape().back();
        const size_t kk = std::min(k_, N);
        idx.resize(batched ? std::vector<size_t>{B, kk} : std::vector<size_t>{kk});
        const float* sc = s.data(this->here());
        int32_t* out = idx.data(this->here());
        for (size_t b = 0; b < B; ++b) ref_topk(sc + b * N, N, kk, out + b * kk);
    }

private:
    size_t k_;
};

/// Threshold retrieval (mode=index): every entry whose score >= threshold.
template <typename ScoreT, typename IndexT>
class ThresholdRetrieval : public Retrieval<ScoreT, NoData, IndexT, NoData, RetMode::INDEX> {
public:
    explicit ThresholdRetrieval(float threshold, std::string name = "retrieval")
        : Retrieval<ScoreT, NoData, IndexT, NoData, RetMode::INDEX>(std::move(name)), threshold_(threshold) {
        if constexpr (std::is_same_v<typename ScoreT::value_type, float>) HETEROLLM_NATIVE_DENSE();
    }

protected:
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const ScoreT& s, IndexT& idx) override {
        if constexpr (std::is_same_v<typename ScoreT::value_type, float>) {
            const int32_t* sel = nullptr;
            const size_t n = hip_threshold_f32(s.data(this->here()), s.numel(), threshold_, &sel);
            idx.resize({n});
            hip_copy(idx.data(this->here()), sel, n * sizeof(int32_t));
        }
    }
#endif
    void run_ref_kernel(const ScoreT& s, IndexT& idx) override {
        const size_t N = s.numel();
        std::vector<int32_t> tmp(N);
        size_t n = ref_threshold(s.data(this->here()), N, threshold_, tmp.data());
        idx.resize({n});
        std::copy(tmp.begin(), tmp.begin() + static_cast<long>(n), idx.data(this->here()));
    }

private:
    float threshold_;
};

/// KV cache memory: field 0 keys [L, D], field 1 values [L, D].
class KVCache : public Memory<float> {
public:
    KVCache() { add_typed_field<float>("values"); }
    std::string type_name() const override { return "KVCache"; }
    size_t length() const { return dim(0); }
    size_t head_dim() const { return dim(1); }
    void check_format() const override {
        if (field(1).shape != shape()) throw FormatError("KVCache keys and values must have the same shape");
    }
};

/// Attention query q [D] and field 1 q_index: q quantized to int16 for page scoring [D].
class AttnQuery : public InputQuery<float> {
public:
    AttnQuery() { add_typed_field<int16_t>("q_index"); }
    std::string type_name() const override { return "AttnQuery"; }
};

inline int16_t quantize_int16(float v) {
    const float r = std::round(v);
    return static_cast<int16_t>(std::min(32767.0f, std::max(-32768.0f, r)));
}

/// Attention output [D].
class AttnOutput : public Output<float> {
public:
    std::string type_name() const override { return "AttnOutput"; }
};

/// Selected block (page) ids.
class BlockIds : public RetIndex<int32_t> {
public:
    std::string type_name() const override { return "BlockIds"; }
};

/// Block-sparse attention (mode=index) over the KV rows covered by the selected blocks.
class BlockSparseAttention : public ApplyMem<KVCache, BlockIds, NoData, AttnQuery, AttnOutput, RetMode::INDEX> {
public:
    explicit BlockSparseAttention(size_t block_size, std::string name = "apply_mem")
        : ApplyMem(std::move(name)), block_size_(block_size) {
        HETEROLLM_NATIVE_DENSE();
    }

protected:
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const KVCache& kv, const BlockIds& blocks, const AttnQuery& q, AttnOutput& out) override {
        out.resize({kv.head_dim()});
        hip_block_attention(q.data(here()), kv.data(here()), kv.field_data<float>(1, here()), kv.length(),
                            kv.head_dim(), blocks.data(here()), blocks.numel(), block_size_, out.data(here()));
    }
#endif
    void run_ref_kernel(const KVCache& kv, const BlockIds& blocks, const AttnQuery& q, AttnOutput& out) override {
        const size_t D = kv.head_dim();
        auto rows = block_rows(blocks.data(here()), blocks.numel(), block_size_, kv.length());
        out.resize({D});
        ref_attend_rows(q.data(here()), kv.data(here()), kv.field_data<float>(1, here()), D, rows.data(), rows.size(),
                        out.data(here()));
        HL_PERF_READ_BYTES(kv, 2 * rows.size() * D * sizeof(float));
    }

private:
    size_t block_size_;
};

/// Fill a KV cache and an attention query (with its int16 copy) with synthetic data.
inline void fill_kv_and_query(Pipeline& p, size_t L, size_t D, uint64_t seed, float index_scale = 64.0f) {
    auto& kv = p.get<KVCache>();
    kv.assign(random_floats(L * D, seed), {L, D});
    kv.assign_field<float>(1, random_floats(L * D, seed + 1), {L, D});
    auto q = random_floats(D, seed + 2);
    std::vector<int16_t> qi(D);
    for (size_t d = 0; d < D; ++d) qi[d] = quantize_int16(q[d] * index_scale);
    auto& aq = p.get<AttnQuery>();
    aq.assign(q, {D});
    aq.assign_field<int16_t>(1, qi, {D});
}

}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_COMMON_H_
