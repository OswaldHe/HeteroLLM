/**
 * @file dsa_hip.cpp
 * @brief Native dense (HIP) kernels of the DSA pipeline and the generic
 *        float top-k. Compiled with hipcc when HIP=1.
 */
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <rocblas/rocblas.h>

#include <cmath>
#include <memory>

#include "../dsa.h"

namespace heterollm {
namespace lib {
namespace {

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw Error(std::string("HIP ") + what + ": " + hipGetErrorString(e));
}

constexpr int kWave = 64;

__device__ inline int16_t quantize16(float v) {
    float r = roundf(v);  // half away from zero, like std::round on the host
    return static_cast<int16_t>(fminf(32767.0f, fmaxf(-32768.0f, r)));
}

// RoPE on dimension pairs + int16 quantization of projected rows [tokens][Di].
__global__ void rope_quantize(const float* rows, int16_t* out, size_t tokens, int L, int Di, float scale) {
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    const size_t pairs = static_cast<size_t>(Di / 2);
    if (i >= tokens * pairs) return;
    const size_t t = i / pairs;
    const int j = static_cast<int>(i % pairs);
    const int l = static_cast<int>(t % L);
    float theta = static_cast<float>(l) * powf(10000.0f, -2.0f * j / Di);
    float cs = cosf(theta), sn = sinf(theta);
    const float* row = rows + t * Di;
    out[t * Di + 2 * j] = quantize16((row[2 * j] * cs - row[2 * j + 1] * sn) * scale);
    out[t * Di + 2 * j + 1] = quantize16((row[2 * j] * sn + row[2 * j + 1] * cs) * scale);
}

// One lane per index head; a wavefront scores kBlockTokens tokens per pass
// (register blocking: one query load feeds kBlockTokens multiply-accumulates)
// and kPasses passes, so the transposed query tile is loaded once per
// kWavesPerBlock * kPasses * kBlockTokens tokens. int16 products in 32 bits,
// 64-bit sums (exact), ReLU, then the weighted sum in head order with explicit
// rounding (bit-identical to the reference).
constexpr int kWavesPerBlock = 4;
constexpr int kBlockTokens = 4;
constexpr int kPasses = 4;
typedef short short2_t __attribute__((ext_vector_type(2)));

// Max |v| over n int16 values into *out (atomicMax over blocks).
__global__ void abs_max16(const int16_t* v, size_t n, int* out) {
    int m = 0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        m = max(m, abs(static_cast<int>(v[i])));
    for (int off = kWave / 2; off > 0; off >>= 1) m = max(m, __shfl_down(m, off, kWave));
    if (threadIdx.x % kWave == 0) atomicMax(out, m);
}

// Same tiling as lightning_indexer, int32 accumulators fed by v_dot2_i32_i16 over
// dimension pairs; exact when max|q| max|k| Di < 2^31 (checked by the caller).
__global__ void lightning_indexer_dot2(const int16_t* k, const int16_t* q, const float* w, float* out, int L, int H,
                                       int Di) {
    extern __shared__ int32_t sm32[];
    const int D2 = Di / 2;
    int32_t* qt = sm32;                                                   // [D2][H] packed pairs
    int32_t* krow = sm32 + D2 * H;                                        // [waves][kBlockTokens][D2]
    float* part = reinterpret_cast<float*>(krow + kWavesPerBlock * kBlockTokens * D2);  // [waves][kBlockTokens][H]
    const int b = blockIdx.y;
    const int32_t* q2 = reinterpret_cast<const int32_t*>(q + static_cast<size_t>(b) * H * Di);
    for (int i = threadIdx.x; i < H * D2; i += blockDim.x) {
        const int h = i / D2, c = i % D2;
        qt[c * H + h] = q2[i];
    }
    const int wid = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    int32_t* kw = krow + wid * kBlockTokens * D2;
    float* pw = part + wid * kBlockTokens * H;
    const int32_t* k2 = reinterpret_cast<const int32_t*>(k);
    for (int pass = 0; pass < kPasses; ++pass) {
        const int l0 = ((blockIdx.x * kPasses + pass) * kWavesPerBlock + wid) * kBlockTokens;
        for (int i = lane; i < kBlockTokens * D2; i += kWave) {
            const int l = min(l0 + i / D2, L - 1);
            kw[i] = k2[(static_cast<size_t>(b) * L + l) * D2 + i % D2];
        }
        __syncthreads();
        for (int h = lane; h < H; h += kWave) {
            int acc[kBlockTokens] = {};
            for (int c = 0; c < D2; ++c) {
                const int32_t qv = qt[c * H + h];
                const short2_t qp = *reinterpret_cast<const short2_t*>(&qv);
                for (int t = 0; t < kBlockTokens; ++t)
                    acc[t] = __builtin_amdgcn_sdot2(qp, *reinterpret_cast<const short2_t*>(&kw[t * D2 + c]), acc[t], false);
            }
            for (int t = 0; t < kBlockTokens; ++t) pw[t * H + h] = static_cast<float>(acc[t] > 0 ? acc[t] : 0);
        }
        __syncthreads();
        if (lane < kBlockTokens && l0 + lane < L) {
            float total = 0.0f;
            for (int h = 0; h < H; ++h) total = __fadd_rn(total, __fmul_rn(w[b * H + h], pw[lane * H + h]));
            out[static_cast<size_t>(b) * L + l0 + lane] = total;
        }
        __syncthreads();
    }
}

// One token per lane, its key row in registers (D4 x 8 int16), the query as packed
// pairs in LDS read 128 bits at a time; v_dot2_i32_i16 with int32 accumulators
// (exact under the caller's overflow bound); ReLU-weighted head sum in head order.
template <int D4>
__global__ void lightning_indexer_tok(const int16_t* k, const int16_t* q, const float* w, float* out, int L, int H) {
    extern __shared__ int4 smq[];  // [H][D4] (8 int16 each)
    float* ws = reinterpret_cast<float*>(smq + H * D4);
    const int b = blockIdx.y;
    const int4* q4 = reinterpret_cast<const int4*>(q + static_cast<size_t>(b) * H * D4 * 8);
    for (int i = threadIdx.x; i < H * D4; i += blockDim.x) smq[i] = q4[i];
    for (int h = threadIdx.x; h < H; h += blockDim.x) ws[h] = w[b * H + h];
    __syncthreads();
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= L) return;
    const int4* kr = reinterpret_cast<const int4*>(k + (static_cast<size_t>(b) * L + l) * D4 * 8);
    int4 kreg[D4];
#pragma unroll
    for (int c = 0; c < D4; ++c) kreg[c] = kr[c];
    float total = 0.0f;
    for (int h = 0; h < H; ++h) {
        int acc = 0;
#pragma unroll
        for (int c = 0; c < D4; ++c) {
            const int4 qv = smq[h * D4 + c];
            acc = __builtin_amdgcn_sdot2(*reinterpret_cast<const short2_t*>(&qv.x), *reinterpret_cast<const short2_t*>(&kreg[c].x), acc, false);
            acc = __builtin_amdgcn_sdot2(*reinterpret_cast<const short2_t*>(&qv.y), *reinterpret_cast<const short2_t*>(&kreg[c].y), acc, false);
            acc = __builtin_amdgcn_sdot2(*reinterpret_cast<const short2_t*>(&qv.z), *reinterpret_cast<const short2_t*>(&kreg[c].z), acc, false);
            acc = __builtin_amdgcn_sdot2(*reinterpret_cast<const short2_t*>(&qv.w), *reinterpret_cast<const short2_t*>(&kreg[c].w), acc, false);
        }
        total = __fadd_rn(total, __fmul_rn(ws[h], static_cast<float>(acc > 0 ? acc : 0)));
    }
    out[static_cast<size_t>(b) * L + l] = total;
}

__global__ void lightning_indexer(const int16_t* k, const int16_t* q, const float* w, float* out, int L, int H, int Di) {
    extern __shared__ int16_t sm16[];
    int16_t* qt = sm16;                                                   // [Di][H]
    int16_t* krow = sm16 + Di * H;                                        // [waves][kBlockTokens][Di]
    float* part = reinterpret_cast<float*>(krow + kWavesPerBlock * kBlockTokens * Di);  // [waves][kBlockTokens][H]
    const int b = blockIdx.y;
    for (int i = threadIdx.x; i < H * Di; i += blockDim.x) {
        const int h = i / Di, c = i % Di;
        qt[c * H + h] = q[static_cast<size_t>(b) * H * Di + i];
    }
    const int wid = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    int16_t* kw = krow + wid * kBlockTokens * Di;
    float* pw = part + wid * kBlockTokens * H;
    for (int pass = 0; pass < kPasses; ++pass) {
        const int l0 = ((blockIdx.x * kPasses + pass) * kWavesPerBlock + wid) * kBlockTokens;
        for (int i = lane; i < kBlockTokens * Di; i += kWave) {
            const int l = min(l0 + i / Di, L - 1);
            kw[i] = k[(static_cast<size_t>(b) * L + l) * Di + i % Di];
        }
        __syncthreads();
        for (int h = lane; h < H; h += kWave) {
            long long acc[kBlockTokens] = {};
            for (int c = 0; c < Di; ++c) {
                const int qv = qt[c * H + h];
                for (int t = 0; t < kBlockTokens; ++t) acc[t] += qv * static_cast<int>(kw[t * Di + c]);
            }
            for (int t = 0; t < kBlockTokens; ++t) pw[t * H + h] = static_cast<float>(acc[t] > 0 ? acc[t] : 0);
        }
        __syncthreads();
        if (lane < kBlockTokens && l0 + lane < L) {
            float total = 0.0f;
            for (int h = 0; h < H; ++h) total = __fadd_rn(total, __fmul_rn(w[b * H + h], pw[lane * H + h]));
            out[static_cast<size_t>(b) * L + l0 + lane] = total;
        }
        __syncthreads();
    }
}

// Sparse latent attention (MQA over the shared latent rows):
// gather the selected rows, logits = Q S^T (rocBLAS), row softmax, out = P S (rocBLAS).
__global__ void gather_rows(const float* x, const int32_t* ids, float* sel, int L, int Dl, int K) {
    const int b = blockIdx.z, j = blockIdx.y;
    const float* row = x + (static_cast<size_t>(b) * L + ids[b * K + j]) * Dl;
    float* dst = sel + (static_cast<size_t>(b) * K + j) * Dl;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < Dl; c += gridDim.x * blockDim.x) dst[c] = row[c];
}

__device__ float block_reduce(float v, float* scratch, bool is_max) {
    const int lane = threadIdx.x % kWave, wid = threadIdx.x / kWave, nw = blockDim.x / kWave;
    for (int off = kWave / 2; off > 0; off >>= 1) {
        float o = __shfl_down(v, off, kWave);
        v = is_max ? fmaxf(v, o) : v + o;
    }
    if (lane == 0) scratch[wid] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float r = scratch[0];
        for (int i = 1; i < nw; ++i) r = is_max ? fmaxf(r, scratch[i]) : r + scratch[i];
        scratch[0] = r;
    }
    __syncthreads();
    float r = scratch[0];
    __syncthreads();
    return r;
}

// (2) softmax over the K selected rows, one block per (b, h).
__global__ void attention_softmax(float* p, int K) {
    __shared__ float scratch[16];
    float* row = p + static_cast<size_t>(blockIdx.x) * K;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < K; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = block_reduce(mx, scratch, true);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < K; j += blockDim.x) {
        row[j] = expf(row[j] - mx);
        sum += row[j];
    }
    sum = block_reduce(sum, scratch, false);
    for (int j = threadIdx.x; j < K; j += blockDim.x) row[j] /= sum;
}

__global__ void segment_iota(int32_t* v, int* offsets, size_t n, int seg) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) v[i] = static_cast<int32_t>(i % seg);
    if (i <= n / seg && i * seg <= n) offsets[i] = static_cast<int>(i * seg);
}

__global__ void take_prefix(const int32_t* sorted, int32_t* out, int N, int K, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B * K) out[i] = sorted[(i / K) * static_cast<size_t>(N) + i % K];
}

/// Device scratch reused across calls (grows on demand).
struct Scratch {
    void* p = nullptr;
    size_t bytes = 0;
    void* get(size_t n) {
        if (n > bytes) {
            if (p) (void)hipFree(p);
            check(hipMalloc(&p, n), "hipMalloc(scratch)");
            bytes = n;
        }
        return p;
    }
};

rocblas_handle blas_handle() {
    static thread_local rocblas_handle h = [] {
        rocblas_handle r;
        if (rocblas_create_handle(&r) != rocblas_status_success) throw Error("rocblas_create_handle failed");
        return r;
    }();
    return h;
}

void blas_check(rocblas_status st) {
    if (st != rocblas_status_success) throw Error(std::string("rocBLAS: ") + rocblas_status_to_string(st));
}

}  // namespace

void hip_topk_f32(const float* score, size_t B, size_t N, size_t K, int32_t* out) {
    static thread_local Scratch keys, vals_in, vals_out, offsets, temp;
    const size_t n = B * N;
    auto* kout = static_cast<float*>(keys.get(n * sizeof(float)));
    auto* vin = static_cast<int32_t*>(vals_in.get(n * sizeof(int32_t)));
    auto* vout = static_cast<int32_t*>(vals_out.get(n * sizeof(int32_t)));
    auto* off = static_cast<int*>(offsets.get((B + 1) * sizeof(int)));
    segment_iota<<<(n + 255) / 256, 256>>>(vin, off, n, static_cast<int>(N));
    // Stable radix sorts: ties keep ascending index, as in the reference.
    size_t tb = 0;
    if (B == 1) {
        check(hipcub::DeviceRadixSort::SortPairsDescending(nullptr, tb, score, kout, vin, vout, n), "topk sizing");
        check(hipcub::DeviceRadixSort::SortPairsDescending(temp.get(tb), tb, score, kout, vin, vout, n), "topk sort");
    } else {
        check(hipcub::DeviceSegmentedRadixSort::SortPairsDescending(nullptr, tb, score, kout, vin, vout, n, B, off,
                                                                    off + 1), "topk sizing");
        check(hipcub::DeviceSegmentedRadixSort::SortPairsDescending(temp.get(tb), tb, score, kout, vin, vout, n, B, off,
                                                                    off + 1), "topk sort");
    }
    take_prefix<<<(B * K + 255) / 256, 256>>>(vout, out, static_cast<int>(N), static_cast<int>(K), static_cast<int>(B));
    check(hipGetLastError(), "topk");
}

namespace dsa {

void IndexKeyProjection::run_dense_kernel(const LatentKV& kv, KeyIndex& idx) {
    const size_t B = kv.dim(0), L = kv.dim(1), Dl = cfg_.d_latent, Di = cfg_.d_index, tokens = B * L;
    if (!w_dev_) {  // weights stay resident on the dense unit
        w_dev_ = UnifiedRuntime::get().handler(Location::DENSE).allocate(w_.size() * sizeof(float));
        w_dev_->write_from_host(w_.data(), w_.size() * sizeof(float));
    }
    rocblas_handle blas = blas_handle();
    static thread_local Scratch proj;
    auto* rows = static_cast<float*>(proj.get(tokens * Di * sizeof(float)));
    // Row-major rows[tokens][Di] = x[tokens][Dl] * W[Dl][Di]  <=>  column-major rows^T = W^T x^T.
    const float one = 1.0f, zero = 0.0f;
    blas_check(rocblas_sgemm(blas, rocblas_operation_none, rocblas_operation_none, static_cast<int>(Di),
                             static_cast<int>(tokens), static_cast<int>(Dl), &one,
                             static_cast<const float*>(w_dev_->data()), static_cast<int>(Di), kv.data(here()),
                             static_cast<int>(Dl), &zero, rows, static_cast<int>(Di)));
    idx.resize({B, L, Di});
    const size_t work = tokens * (Di / 2);
    rope_quantize<<<(work + 255) / 256, 256>>>(rows, idx.data(here()), tokens, static_cast<int>(L), static_cast<int>(Di),
                                               cfg_.index_scale);
    check(hipGetLastError(), "rope_quantize");
}

void LightningIndexer::run_dense_kernel(const KeyIndex& idx, const Query& q, IndexScore& s) {
    const size_t B = idx.dim(0), L = idx.dim(1), Di = idx.dim(2), H = cfg_.index_heads;
    s.resize({B, L});
    const size_t per_block = kWavesPerBlock * kPasses * kBlockTokens;
    dim3 grid((L + per_block - 1) / per_block, B);
    const size_t shmem = (H * Di + kWavesPerBlock * kBlockTokens * Di) * sizeof(int16_t) +
                         kWavesPerBlock * kBlockTokens * H * sizeof(float);
    // Overflow bound for 32-bit accumulation: max|k| per key-index version, max|q| per call.
    static thread_local Scratch max_buf;
    auto* mx = static_cast<int*>(max_buf.get(2 * sizeof(int)));
    int host[2] = {kmax_, 0};
    if (idx.version() != kmax_version_) {
        check(hipMemset(mx, 0, 2 * sizeof(int)), "hipMemset");
        abs_max16<<<256, 256>>>(idx.data(here()), B * L * Di, mx);
        abs_max16<<<1, 256>>>(q.data(here()), B * H * Di, mx + 1);
        check(hipMemcpy(host, mx, 2 * sizeof(int), hipMemcpyDeviceToHost), "hipMemcpy");
        kmax_ = host[0];
        kmax_version_ = idx.version();
    } else {
        check(hipMemset(mx + 1, 0, sizeof(int)), "hipMemset");
        abs_max16<<<1, 256>>>(q.data(here()), B * H * Di, mx + 1);
        check(hipMemcpy(host + 1, mx + 1, sizeof(int), hipMemcpyDeviceToHost), "hipMemcpy");
    }
    const bool narrow = Di % 2 == 0 && static_cast<int64_t>(kmax_) * host[1] * static_cast<int64_t>(Di) < (int64_t{1} << 31);
    if (narrow && Di == 128) {
        lightning_indexer_tok<16><<<dim3((L + 255) / 256, B), 256, H * 16 * sizeof(int4) + H * sizeof(float)>>>(
            idx.data(here()), q.data(here()), q.field_data<float>(1, here()), s.data(here()), static_cast<int>(L),
            static_cast<int>(H));
    } else if (narrow) {
        lightning_indexer_dot2<<<grid, kWavesPerBlock * kWave, shmem>>>(idx.data(here()), q.data(here()),
                                                                       q.field_data<float>(1, here()), s.data(here()),
                                                                       static_cast<int>(L), static_cast<int>(H),
                                                                       static_cast<int>(Di));
    } else {
        lightning_indexer<<<grid, kWavesPerBlock * kWave, shmem>>>(idx.data(here()), q.data(here()),
                                                                  q.field_data<float>(1, here()), s.data(here()),
                                                                  static_cast<int>(L), static_cast<int>(H), static_cast<int>(Di));
    }
    check(hipGetLastError(), "lightning_indexer");
}

void SparseLatentAttention::run_dense_kernel(const LatentKV& kv, const TopKIds& ids, const Query& q, AttnOut& out) {
    const size_t B = kv.dim(0), L = kv.dim(1), Dl = kv.dim(2), H = cfg_.heads, K = ids.dim(1);
    out.resize({B, H, Dl});
    static thread_local Scratch sel_buf, logit_buf;
    auto* sel = static_cast<float*>(sel_buf.get(B * K * Dl * sizeof(float)));
    auto* p = static_cast<float*>(logit_buf.get(B * H * K * sizeof(float)));
    const int iL = static_cast<int>(L), iD = static_cast<int>(Dl), iH = static_cast<int>(H), iK = static_cast<int>(K);
    gather_rows<<<dim3((Dl + 255) / 256, K, B), 256>>>(kv.data(here()), ids.data(here()), sel, iL, iD, iK);
    rocblas_handle h = blas_handle();
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dl)), one = 1.0f, zero = 0.0f;
    // Row-major logits[H][K] = Q[H][Dl] S[K][Dl]^T  ==  column-major (K x H) = S'^T Q'.
    blas_check(rocblas_sgemm_strided_batched(h, rocblas_operation_transpose, rocblas_operation_none, iK, iH, iD, &scale,
                                             sel, iD, static_cast<rocblas_stride>(K * Dl), q.field_data<float>(2, here()),
                                             iD, static_cast<rocblas_stride>(H * Dl), &zero, p, iK,
                                             static_cast<rocblas_stride>(H * K), static_cast<int>(B)));
    attention_softmax<<<B * H, 256>>>(p, iK);
    // Row-major out[H][Dl] = P[H][K] S[K][Dl]  ==  column-major (Dl x H) = S' P'.
    blas_check(rocblas_sgemm_strided_batched(h, rocblas_operation_none, rocblas_operation_none, iD, iH, iK, &one, sel, iD,
                                             static_cast<rocblas_stride>(K * Dl), p, iK,
                                             static_cast<rocblas_stride>(H * K), &zero, out.data(here()), iD,
                                             static_cast<rocblas_stride>(H * Dl), static_cast<int>(B)));
    check(hipGetLastError(), "sparse_latent_attention");
}

}  // namespace dsa
}  // namespace lib
}  // namespace heterollm
