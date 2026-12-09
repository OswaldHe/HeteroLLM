/**
 * @file recurrent_hip.cpp
 * @brief Native dense (HIP) kernels of HMT and Engram (variants generic and
 *        deepseek). Compiled with hipcc when HIP=1.
 */
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cmath>

#include "../recurrent.h"

namespace heterollm {
namespace lib {
namespace {

constexpr int kWave = 64;

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw Error(std::string("HIP ") + what + ": " + hipGetErrorString(e));
}

/// Device scratch reused across calls (grows on demand), one per purpose.
void* scratch(int slot, size_t bytes) {
    static thread_local void* ptr[4] = {};
    static thread_local size_t cap[4] = {};
    if (bytes > cap[slot]) {
        if (ptr[slot]) check(hipFree(ptr[slot]), "hipFree(scratch)");
        check(hipMalloc(&ptr[slot], bytes), "hipMalloc(scratch)");
        cap[slot] = bytes;
    }
    return ptr[slot];
}

rocblas_handle blas() {
    static thread_local rocblas_handle h = [] {
        rocblas_handle r;
        if (rocblas_create_handle(&r) != rocblas_status_success) throw Error("rocblas_create_handle failed");
        return r;
    }();
    return h;
}

/// Sum (or max) over a block of up to 1024 threads; every thread gets the result.
template <typename T> __device__ T block_reduce(T v, T* sh, bool is_max) {
    const int lane = threadIdx.x % kWave, wid = threadIdx.x / kWave, nw = (blockDim.x + kWave - 1) / kWave;
    for (int off = kWave / 2; off > 0; off >>= 1) {
        T o = __shfl_down(v, off, kWave);
        v = is_max ? (o > v ? o : v) : v + o;
    }
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        T r = sh[0];
        for (int i = 1; i < nw; ++i) r = is_max ? (sh[i] > r ? sh[i] : r) : r + sh[i];
        sh[0] = r;
    }
    __syncthreads();
    T r = sh[0];
    __syncthreads();
    return r;
}

// ---- HMT ----

// One block: scaled dot products with every memory key, then softmax.
__global__ void cross_attention(const float* k, const float* q, float* out, int N, int Dk) {
    __shared__ float sh[16];
    const float scale = 1.0f / sqrtf(static_cast<float>(Dk));
    float mx = -INFINITY;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float acc = 0.0f;
        for (int d = 0; d < Dk; ++d) acc += q[d] * k[static_cast<size_t>(n) * Dk + d];
        out[n] = acc * scale;
        mx = fmaxf(mx, out[n]);
    }
    mx = block_reduce(mx, sh, true);
    float sum = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        out[n] = expf(out[n] - mx);
        sum += out[n];
    }
    sum = block_reduce(sum, sh, false);
    for (int n = threadIdx.x; n < N; n += blockDim.x) out[n] /= sum;
}

// One thread per dimension: r_d = sum_n p_n M_{n,d}.
__global__ void soft_recall(const float* p, const float* m, float* r, int N, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int n = 0; n < N; ++n) acc += p[n] * m[static_cast<size_t>(n) * D + d];
    r[d] = acc;
}

// ---- Engram, variant=generic ----

__device__ uint64_t ngram_hash_dev(const int32_t* tokens, int pos, int order, uint64_t head) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (head * 0xBF58476D1CE4E5B9ull);
    for (int i = 0; i < order; ++i) {
        uint64_t t = pos >= i ? static_cast<uint64_t>(static_cast<uint32_t>(tokens[pos - i])) : 0ull;
        h = (h ^ t) * 0x100000001B3ull;
        h ^= h >> 29;
    }
    return h;
}

__global__ void ngram_rows(const int64_t* lay, const int32_t* tok, int64_t* out, int S, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * H) return;
    const int s = i / H, h = i % H;
    const uint64_t key = ngram_hash_dev(tok, s, 2 + h % 2, static_cast<uint64_t>(h));
    out[i] = lay[h * 2] + static_cast<int64_t>(key % static_cast<uint64_t>(lay[h * 2 + 1]));
}

__global__ void gather_sum(const int64_t* rows, const float* tab, float* out, int S, int H, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * D) return;
    const int s = i / D, d = i % D;
    float acc = 0.0f;  // heads in order, like the functional definition
    for (int h = 0; h < H; ++h) acc += tab[rows[static_cast<size_t>(s) * H + h] * D + d];
    out[i] = acc;
}

// One block per token: h + sigmoid(h.e / sqrt(D)) e.
__global__ void gated_residual(const float* e, const float* hid, float* out, int D) {
    __shared__ float sh[16];
    const size_t base = static_cast<size_t>(blockIdx.x) * D;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dot += hid[base + d] * e[base + d];
    dot = block_reduce(dot, sh, false);
    const float g = 1.0f / (1.0f + expf(-dot / sqrtf(static_cast<float>(D))));
    for (int d = threadIdx.x; d < D; d += blockDim.x) out[base + d] = hid[base + d] + g * e[base + d];
}

// ---- Engram, variant=deepseek ----

__global__ void mult_xor_rows(const int64_t* lay, const int32_t* tok, int64_t* out, int S, int H, int64_t pad,
                              int64_t m0, int64_t m1, int64_t m2) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= S) return;
    constexpr uint64_t kMask = (1ull << 40) - 1;
    const uint64_t s0 = static_cast<uint64_t>(static_cast<int64_t>(tok[t]));
    const uint64_t s1 = static_cast<uint64_t>(t >= 1 ? static_cast<int64_t>(tok[t - 1]) : pad);
    const uint64_t s2 = static_cast<uint64_t>(t >= 2 ? static_cast<int64_t>(tok[t - 2]) : pad);
    const uint64_t mix2 = ((s0 * static_cast<uint64_t>(m0)) ^ (s1 * static_cast<uint64_t>(m1))) & kMask;
    const uint64_t mix3 = (mix2 ^ (s2 * static_cast<uint64_t>(m2))) & kMask;
    for (int h = 0; h < H; ++h) {
        const uint64_t mix = h < H / 2 ? mix2 : mix3;
        out[static_cast<size_t>(t) * H + h] = lay[h * 2] + static_cast<int64_t>(mix % static_cast<uint64_t>(lay[h * 2 + 1]));
    }
}

__global__ void gather16(const int64_t* rows, const int16_t* tab, int16_t* x, int S, int H, int E) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * H * E) return;
    const int s = i / (H * E), h = (i / E) % H, e = i % E;
    x[i] = tab[rows[static_cast<size_t>(s) * H + h] * E + e];
}

// One wavefront per (token, output row): exact int64 dot product.
__global__ void project16(const int16_t* x, const int16_t* w, float* out, int S, int R, int C) {
    const int idx = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave, lane = threadIdx.x % kWave;
    if (idx >= S * R) return;
    const int s = idx / R, o = idx % R;
    const int16_t* xs = x + static_cast<size_t>(s) * C;
    const int16_t* wo = w + static_cast<size_t>(o) * C;
    long long acc = 0;
    for (int c = lane; c < C; c += kWave) acc += static_cast<int>(xs[c]) * static_cast<int>(wo[c]);
    for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_down(acc, off, kWave);
    if (lane == 0) out[idx] = static_cast<float>(acc);
}

__device__ float rms_inv_block(const float* x, int D, float* sh) {
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sq += x[d] * x[d];
    sq = block_reduce(sq, sh, false);
    return 1.0f / sqrtf(sq / static_cast<float>(D) + 1e-5f);
}

// One block per (token, group): RMSNorm gate, gated value u and its RMS inverse.
__global__ void engram_gate(const float* kv, const float* hid, const float* n1, const float* n2, float* u, float* uinv,
                            int G, int D) {
    __shared__ float sh[16];
    __shared__ double shd[16];
    const int t = blockIdx.x / G, g = blockIdx.x % G;
    const float* k = kv + static_cast<size_t>(t) * (G + 1) * D + static_cast<size_t>(g) * D;
    const float* val = kv + static_cast<size_t>(t) * (G + 1) * D + static_cast<size_t>(G) * D;
    const float* h = hid + (static_cast<size_t>(t) * G + g) * D;
    const float ik = rms_inv_block(k, D, sh), ih = rms_inv_block(h, D, sh);
    double dot = 0.0;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        dot += static_cast<double>(k[d] * ik * n1[g * D + d]) * static_cast<double>(h[d] * ih * n2[g * D + d]);
    dot = block_reduce(dot, shd, false);
    float score = static_cast<float>(dot / sqrt(static_cast<double>(D)));
    const float sign = score >= 0.0f ? 1.0f : -1.0f;
    score = sqrtf(fmaxf(fabsf(score), 1e-6f)) * sign;
    const float gate = 1.0f / (1.0f + expf(-score));
    float* ug = u + (static_cast<size_t>(t) * G + g) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ug[d] = gate * val[d];
    __syncthreads();
    const float iu = rms_inv_block(ug, D, sh);
    if (threadIdx.x == 0) uinv[t * G + g] = iu;
}

// One thread per (token, channel): causal dilated conv of RMSNorm(u), SiLU, residuals.
__global__ void engram_conv(const float* u, const float* uinv, const float* hid, const float* conv, const float* cnorm,
                            float* out, int S, int G, int D, int K, int dil) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * G * D) return;
    const int t = i / (G * D), ch = i % (G * D), g = ch / D;
    float acc = 0.0f;
    for (int j = 0; j < K && j * dil <= t; ++j) {
        const int src = t - j * dil;
        acc += conv[ch * K + j] * (u[static_cast<size_t>(src) * G * D + ch] * uinv[src * G + g] * cnorm[ch]);
    }
    out[i] = u[i] + acc / (1.0f + expf(-acc)) + hid[i];
}

__global__ void head_layout(const int64_t* rows, int H, int64_t* out) {
    if (threadIdx.x != 0) return;
    int64_t offset = 0;
    for (int h = 0; h < H; ++h) {
        out[h * 2] = offset;
        out[h * 2 + 1] = rows[h];
        offset += rows[h];
    }
}

unsigned blocks(size_t n, unsigned per) { return static_cast<unsigned>((n + per - 1) / per); }

}  // namespace

namespace hmt {

void KeyProjection::run_dense_kernel(const MemoryBank& m, MemoryKeys& k) {
    const size_t N = m.dim(0), D = m.dim(1);
    if (!w_dev_) {
        w_dev_ = UnifiedRuntime::get().handler(Location::DENSE).allocate(w_.size() * sizeof(float));
        w_dev_->write_from_host(w_.data(), w_.size() * sizeof(float));
    }
    k.resize({N, dk_});
    // Row-major K[N, dk] = M[N, D] W[D, dk]  <=>  column-major K^T = W^T M^T.
    const float one = 1.0f, zero = 0.0f;
    if (rocblas_sgemm(blas(), rocblas_operation_none, rocblas_operation_none, static_cast<rocblas_int>(dk_),
                      static_cast<rocblas_int>(N), static_cast<rocblas_int>(D), &one,
                      static_cast<const float*>(w_dev_->data()), static_cast<rocblas_int>(dk_), m.data(here()),
                      static_cast<rocblas_int>(D), &zero, k.data(here()), static_cast<rocblas_int>(dk_)) !=
        rocblas_status_success)
        throw Error("rocblas_sgemm(hmt key projection) failed");
}

void CrossAttention::run_dense_kernel(const MemoryKeys& k, const SegmentQuery& q, MemoryAttention& s) {
    const size_t N = k.dim(0), Dk = k.dim(1);
    s.resize({N});
    cross_attention<<<1, 1024>>>(k.data(here()), q.data(here()), s.data(here()), static_cast<int>(N), static_cast<int>(Dk));
    check(hipGetLastError(), "cross_attention");
}

void SoftRecall::run_dense_kernel(const MemoryAttention& s, const MemoryBank& m, RecalledMemory& r) {
    const size_t N = m.dim(0), D = m.dim(1);
    r.resize({D});
    soft_recall<<<blocks(D, 256), 256>>>(s.data(here()), m.data(here()), r.data(here()), static_cast<int>(N),
                                         static_cast<int>(D));
    check(hipGetLastError(), "soft_recall");
}

void PrependMemory::run_dense_kernel(const RecalledMemory& r, const SegmentQuery& q, AugmentedSegment& out) {
    const size_t S = q.field(1).shape.at(0), D = q.field(1).shape.at(1);
    out.resize({S + 1, D});
    hip_copy(out.data(here()), r.data(here()), D * sizeof(float));
    hip_copy(out.data(here()) + D, q.field_data<float>(1, here()), S * D * sizeof(float));
}

}  // namespace hmt

namespace engram {

void hip_head_layout(const int64_t* rows, size_t H, int64_t* out) {
    head_layout<<<1, 1>>>(rows, static_cast<int>(H), out);
    check(hipGetLastError(), "head_layout");
}

void NgramHash::run_dense_kernel(const TableLayout& l, const TokenWindow& w, NgramRows& rows) {
    const size_t H = l.dim(0), S = w.numel();
    rows.resize({S, H});
    ngram_rows<<<blocks(S * H, 256), 256>>>(l.data(here()), w.data(here()), rows.data(here()), static_cast<int>(S),
                                            static_cast<int>(H));
    check(hipGetLastError(), "ngram_rows");
}

void Gather::run_dense_kernel(const NgramRows& rows, const EngramTable& t, EngramEmbedding& e) {
    const size_t S = rows.dim(0), H = rows.dim(1), D = t.dim(1);
    e.resize({S, D});
    gather_sum<<<blocks(S * D, 256), 256>>>(rows.data(here()), t.data(here()), e.data(here()), static_cast<int>(S),
                                            static_cast<int>(H), static_cast<int>(D));
    check(hipGetLastError(), "gather_sum");
}

void Gate::run_dense_kernel(const EngramEmbedding& e, const TokenWindow& w, GatedHidden& out) {
    const size_t S = e.dim(0), D = e.dim(1);
    out.resize({S, D});
    gated_residual<<<static_cast<unsigned>(S), 256>>>(e.data(here()), w.field_data<float>(1, here()), out.data(here()),
                                                      static_cast<int>(D));
    check(hipGetLastError(), "gated_residual");
}

void MultXorHash::run_dense_kernel(const TableLayout& l, const TokenWindow& w, NgramRows& rows) {
    const size_t H = l.dim(0), S = w.numel();
    rows.resize({S, H});
    mult_xor_rows<<<blocks(S, 128), 128>>>(l.data(here()), w.data(here()), rows.data(here()), static_cast<int>(S),
                                           static_cast<int>(H), pad_, m_[0], m_[1], m_[2]);
    check(hipGetLastError(), "mult_xor_rows");
}

void GatherProject::run_dense_kernel(const NgramRows& rows, const EngramTable16& t, EngramKV& kv) {
    const size_t S = rows.dim(0), H = rows.dim(1), E = t.dim(1), C = H * E;
    if (w_.size() != rows_ * C) throw TypeError("engram: projection weights do not match heads x embed_dim");
    if (!w_dev_) {
        w_dev_ = UnifiedRuntime::get().handler(Location::DENSE).allocate(w_.size() * sizeof(int16_t));
        w_dev_->write_from_host(w_.data(), w_.size() * sizeof(int16_t));
    }
    kv.resize({S, rows_});
    auto* x = static_cast<int16_t*>(scratch(0, S * C * sizeof(int16_t)));
    gather16<<<blocks(S * C, 256), 256>>>(rows.data(here()), t.data(here()), x, static_cast<int>(S), static_cast<int>(H),
                                          static_cast<int>(E));
    check(hipGetLastError(), "gather16");
    project16<<<blocks(S * rows_, 4), 4 * kWave>>>(x, static_cast<const int16_t*>(w_dev_->data()), kv.data(here()),
                                                   static_cast<int>(S), static_cast<int>(rows_), static_cast<int>(C));
    check(hipGetLastError(), "project16");
}

void GateConv::run_dense_kernel(const EngramKV& kv, const TokenWindow& w, GatedHidden& out) {
    const size_t G = w_.groups, D = w_.hidden, K = w_.conv_k, S = kv.dim(0);
    if (kv.dim(1) != (G + 1) * D) throw TypeError("engram: EngramKV must hold G keys and one value of the hidden size");
    const size_t GD = G * D;
    if (!dev_) {
        std::vector<float> all;
        for (auto* v : {&w_.norm1, &w_.norm2, &w_.conv, &w_.conv_norm}) all.insert(all.end(), v->begin(), v->end());
        dev_ = UnifiedRuntime::get().handler(Location::DENSE).allocate(all.size() * sizeof(float));
        dev_->write_from_host(all.data(), all.size() * sizeof(float));
    }
    const float* n1 = static_cast<const float*>(dev_->data());
    const float* n2 = n1 + GD;
    const float* conv = n2 + GD;
    const float* cnorm = conv + GD * K;
    out.resize({S, GD});
    auto* u = static_cast<float*>(scratch(1, S * GD * sizeof(float)));
    auto* uinv = static_cast<float*>(scratch(2, S * G * sizeof(float)));
    const float* hid = w.field_data<float>(1, here());
    engram_gate<<<static_cast<unsigned>(S * G), 256>>>(kv.data(here()), hid, n1, n2, u, uinv, static_cast<int>(G),
                                                       static_cast<int>(D));
    check(hipGetLastError(), "engram_gate");
    engram_conv<<<blocks(S * GD, 256), 256>>>(u, uinv, hid, conv, cnorm, out.data(here()), static_cast<int>(S),
                                              static_cast<int>(G), static_cast<int>(D), static_cast<int>(K),
                                              static_cast<int>(w_.dilation));
    check(hipGetLastError(), "engram_conv");
}

}  // namespace engram
}  // namespace lib
}  // namespace heterollm
