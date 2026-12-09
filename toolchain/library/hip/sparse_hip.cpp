/**
 * @file sparse_hip.cpp
 * @brief Native dense (HIP) kernels of LServe and SeerAttention-R, and the
 *        block-sparse attention they share. Compiled with hipcc when HIP=1.
 */
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

#include <climits>
#include <cmath>

#include "../sparse_attention.h"

namespace heterollm {
namespace lib {
namespace {

constexpr int kWave = 64;

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw Error(std::string("HIP ") + what + ": " + hipGetErrorString(e));
}

// roundf (half away from zero) like std::round in the functional definition.
__device__ inline int16_t q16(float v) { return static_cast<int16_t>(fminf(32767.0f, fmaxf(-32768.0f, roundf(v)))); }

// One block per page, one thread per dimension: min/max over the page's rows, int16.
__global__ void page_minmax(const float* k, int16_t* out, int L, int D, int page, float scale) {
    const int p = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float lo = k[static_cast<size_t>(p) * page * D + d], hi = lo;
        for (int r = p * page + 1; r < min(L, (p + 1) * page); ++r) {
            const float v = k[static_cast<size_t>(r) * D + d];
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
        out[(static_cast<size_t>(p) * 2) * D + d] = q16(lo * scale);
        out[(static_cast<size_t>(p) * 2 + 1) * D + d] = q16(hi * scale);
    }
}

// One wavefront per page: exact int64 bound sum_d max(q_d min_d, q_d max_d).
__global__ void page_bound(const int16_t* mm, const int16_t* q, float* out, int P, int D) {
    const int p = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave, lane = threadIdx.x % kWave;
    if (p >= P) return;
    long long acc = 0;
    for (int d = lane; d < D; d += kWave) {
        const int a = q[d] * mm[(static_cast<size_t>(p) * 2) * D + d];
        const int b = q[d] * mm[(static_cast<size_t>(p) * 2 + 1) * D + d];
        acc += a > b ? a : b;
    }
    for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_down(acc, off, kWave);
    if (lane == 0) out[p] = static_cast<float>(acc);
}

// One block per gate key: average-pool the block's rows, then project to d_gate.
__global__ void gate_keys(const float* k, const float* w, float* out, int L, int D, int block, int dg) {
    extern __shared__ float pooled[];
    const int n = blockIdx.x, end = min(L, (n + 1) * block);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = 0.0f;
        for (int r = n * block; r < end; ++r) s += k[static_cast<size_t>(r) * D + d];
        pooled[d] = s / static_cast<float>(end - n * block);
    }
    __syncthreads();
    for (int j = threadIdx.x; j < dg; j += blockDim.x) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += pooled[d] * w[d * dg + j];
        out[static_cast<size_t>(n) * dg + j] = acc;
    }
}

__device__ float block_reduce(float v, float* scratch, bool is_max) {
    const int lane = threadIdx.x % kWave, wid = threadIdx.x / kWave, nw = blockDim.x / kWave;
    for (int off = kWave / 2; off > 0; off >>= 1) {
        const float o = __shfl_down(v, off, kWave);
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
    const float r = scratch[0];
    __syncthreads();
    return r;
}

// Single block: scaled gate scores of every key block, then softmax.
__global__ void gate_softmax(const float* g, const float* qg, float* out, int N, int dg) {
    __shared__ float scratch[16];
    const float scale = 1.0f / sqrtf(static_cast<float>(dg));
    float mx = -INFINITY;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float acc = 0.0f;
        for (int d = 0; d < dg; ++d) acc += qg[d] * g[static_cast<size_t>(n) * dg + d];
        out[n] = acc * scale;
        mx = fmaxf(mx, out[n]);
    }
    mx = block_reduce(mx, scratch, true);
    float sum = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        out[n] = expf(out[n] - mx);
        sum += out[n];
    }
    sum = block_reduce(sum, scratch, false);
    for (int n = threadIdx.x; n < N; n += blockDim.x) out[n] /= sum;
}

// Single block: logits over the rows of the selected blocks, softmax, weighted sum of values.
__global__ void block_attention(const float* q, const float* K, const float* V, int L, int D, const int32_t* blocks,
                                int nblocks, int bs, float* out) {
    extern __shared__ float sm[];
    float* qs = sm;            // [D]
    float* p = sm + D;         // [nblocks * bs]
    float* scratch = p + nblocks * bs;
    const int R = nblocks * bs;
    for (int d = threadIdx.x; d < D; d += blockDim.x) qs[d] = q[d];
    __syncthreads();
    const float scale = 1.0f / sqrtf(static_cast<float>(D));
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
        const int r = blocks[i / bs] * bs + i % bs;
        float acc = -INFINITY;
        if (r < L) {
            acc = 0.0f;
            for (int d = 0; d < D; ++d) acc += qs[d] * K[static_cast<size_t>(r) * D + d];
            acc *= scale;
        }
        p[i] = acc;
        mx = fmaxf(mx, acc);
    }
    mx = block_reduce(mx, scratch, true);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
        p[i] = (p[i] == -INFINITY) ? 0.0f : expf(p[i] - mx);
        sum += p[i];
    }
    sum = block_reduce(sum, scratch, false);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < R; ++i) {
            const int r = blocks[i / bs] * bs + i % bs;
            if (r < L) acc += p[i] * V[static_cast<size_t>(r) * D + d];
        }
        out[d] = sum > 0.0f ? acc / sum : 0.0f;  // no selected rows: zeros, like the reference
    }
}

struct AtLeast {
    const float* s;
    float t;
    __device__ bool operator()(int32_t i) const { return s[i] >= t; }
};

}  // namespace

size_t hip_threshold_f32(const float* score, size_t n, float threshold, const int32_t** selected) {
    static thread_local struct { void* p = nullptr; size_t bytes = 0; } out_buf, tmp_buf, cnt_buf;
    auto grow = [](auto& b, size_t bytes) {
        if (bytes > b.bytes) {
            if (b.p) (void)hipFree(b.p);
            check(hipMalloc(&b.p, bytes), "hipMalloc(threshold)");
            b.bytes = bytes;
        }
        return b.p;
    };
    auto* out = static_cast<int32_t*>(grow(out_buf, std::max<size_t>(1, n) * sizeof(int32_t)));
    auto* count = static_cast<int*>(grow(cnt_buf, sizeof(int)));
    hipcub::CountingInputIterator<int32_t> ids(0);
    size_t tb = 0;
    check(hipcub::DeviceSelect::If(nullptr, tb, ids, out, count, static_cast<int>(n), AtLeast{score, threshold}),
          "select sizing");
    check(hipcub::DeviceSelect::If(grow(tmp_buf, tb), tb, ids, out, count, static_cast<int>(n), AtLeast{score, threshold}),
          "select");  // order-preserving: ascending indices like the reference
    int h = 0;
    check(hipMemcpy(&h, count, sizeof(int), hipMemcpyDeviceToHost), "count D2H");
    *selected = out;
    return static_cast<size_t>(h);
}

void hip_copy(void* dst, const void* src, size_t bytes) {
    if (bytes) check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice), "D2D");
}

void hip_block_attention(const float* q, const float* keys, const float* values, size_t len, size_t d,
                         const int32_t* blocks, size_t nblocks, size_t block_size, float* out) {
    const size_t shmem = (d + nblocks * block_size + 16) * sizeof(float);
    block_attention<<<1, 256, shmem>>>(q, keys, values, static_cast<int>(len), static_cast<int>(d), blocks,
                                       static_cast<int>(nblocks), static_cast<int>(block_size), out);
    check(hipGetLastError(), "block_attention");
}

namespace lserve {

void PageIndexBuilder::run_dense_kernel(const KVCache& kv, PageMinMax& idx) {
    const size_t L = kv.length(), D = kv.head_dim(), P = (L + page_ - 1) / page_;
    idx.resize({P, 2, D});
    page_minmax<<<P, 128>>>(kv.data(here()), idx.data(here()), static_cast<int>(L), static_cast<int>(D),
                            static_cast<int>(page_), scale_);
    check(hipGetLastError(), "page_minmax");
}

void MinMaxScore::run_dense_kernel(const PageMinMax& idx, const AttnQuery& q, PageScore& s) {
    const size_t P = idx.dim(0), D = idx.dim(2);
    s.resize({P});
    page_bound<<<(P + 3) / 4, 4 * kWave>>>(idx.data(here()), q.field_data<int16_t>(1, here()), s.data(here()),
                                           static_cast<int>(P), static_cast<int>(D));
    check(hipGetLastError(), "page_bound");
}

// ---- variant=maxdot ----

__global__ void quantize_keys(const float* k, int16_t* out, size_t n, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = q16(k[i] * scale);
}

// One wavefront per page: max over its (up to kPage) tokens of the exact int64 dot.
__global__ void page_max_dot(const int16_t* k, const int16_t* q, float* out, int L, int D, int page, int P) {
    const int p = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave, lane = threadIdx.x % kWave;
    if (p >= P) return;
    long long best = LLONG_MIN;
    for (int t = p * page; t < min(L, (p + 1) * page); ++t) {
        long long acc = 0;
        for (int d = lane; d < D; d += kWave) acc += static_cast<int>(q[d]) * static_cast<int>(k[static_cast<size_t>(t) * D + d]);
        for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_down(acc, off, kWave);
        best = acc > best ? acc : best;  // lane 0 holds the full sum
    }
    if (lane == 0) out[p] = static_cast<float>(best);
}

void KeyQuantizer::run_dense_kernel(const KVCache& kv, PageKeys& k) {
    const size_t n = kv.length() * kv.head_dim();
    k.resize({kv.length(), kv.head_dim()});
    quantize_keys<<<(n + 255) / 256, 256>>>(kv.data(here()), k.data(here()), n, scale_);
    check(hipGetLastError(), "quantize_keys");
}

void PageMaxDot::run_dense_kernel(const PageKeys& k, const AttnQuery& q, PageScore& s) {
    const size_t L = k.dim(0), D = k.dim(1), P = (L + kPage - 1) / kPage;
    s.resize({P});
    page_max_dot<<<(P + 3) / 4, 4 * kWave>>>(k.data(here()), q.field_data<int16_t>(1, here()), s.data(here()),
                                             static_cast<int>(L), static_cast<int>(D), static_cast<int>(kPage),
                                             static_cast<int>(P));
    check(hipGetLastError(), "page_max_dot");
}

}  // namespace lserve

namespace seer {

void GateKeyBuilder::run_dense_kernel(const KVCache& kv, GateKeys& g) {
    const size_t L = kv.length(), D = kv.head_dim(), N = (L + block_ - 1) / block_;
    if (!w_dev_) {
        w_dev_ = UnifiedRuntime::get().handler(Location::DENSE).allocate(w_.size() * sizeof(float));
        w_dev_->write_from_host(w_.data(), w_.size() * sizeof(float));
    }
    g.resize({N, d_gate_});
    gate_keys<<<N, 128, D * sizeof(float)>>>(kv.data(here()), static_cast<const float*>(w_dev_->data()), g.data(here()),
                                             static_cast<int>(L), static_cast<int>(D), static_cast<int>(block_),
                                             static_cast<int>(d_gate_));
    check(hipGetLastError(), "gate_keys");
}

void GateScore::run_dense_kernel(const GateKeys& g, const SeerQuery& q, BlockScore& s) {
    const size_t N = g.dim(0), Dg = g.dim(1);
    s.resize({N});
    gate_softmax<<<1, 1024>>>(g.data(here()), q.field_data<float>(1, here()), s.data(here()), static_cast<int>(N),
                              static_cast<int>(Dg));
    check(hipGetLastError(), "gate_softmax");
}

// ---- variant=int: no FMA contraction or reordering, so the int16 gate keys
// are bit-identical to the functional definition. ----

__global__ void gate_keys16(const float* k, const float* w, int16_t* out, int L, int D, int block, int dg, float scale) {
    extern __shared__ float pooled[];
    const int n = blockIdx.x, end = min(L, (n + 1) * block);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = 0.0f;
        for (int r = n * block; r < end; ++r) s = __fadd_rn(s, k[static_cast<size_t>(r) * D + d]);
        pooled[d] = __fdiv_rn(s, static_cast<float>(end - n * block));
    }
    __syncthreads();
    for (int j = threadIdx.x; j < dg; j += blockDim.x) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc = __fadd_rn(acc, __fmul_rn(pooled[d], w[static_cast<size_t>(d) * dg + j]));
        out[static_cast<size_t>(n) * dg + j] = q16(__fmul_rn(acc, scale));
    }
}

// One wavefront per gate key: exact int64 dot product.
__global__ void gate_int_score(const int16_t* g, const int16_t* q, float* out, int N, int Dg) {
    const int n = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave, lane = threadIdx.x % kWave;
    if (n >= N) return;
    long long acc = 0;
    for (int d = lane; d < Dg; d += kWave) acc += static_cast<int>(q[d]) * static_cast<int>(g[static_cast<size_t>(n) * Dg + d]);
    for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_down(acc, off, kWave);
    if (lane == 0) out[n] = static_cast<float>(acc);
}

void GateKeyQuantizer::run_dense_kernel(const KVCache& kv, GateKeys16& g) {
    const size_t L = kv.length(), D = kv.head_dim(), N = (L + block_ - 1) / block_;
    if (!w_dev_) {
        w_dev_ = UnifiedRuntime::get().handler(Location::DENSE).allocate(w_.size() * sizeof(float));
        w_dev_->write_from_host(w_.data(), w_.size() * sizeof(float));
    }
    g.resize({N, d_gate_});
    gate_keys16<<<N, 128, D * sizeof(float)>>>(kv.data(here()), static_cast<const float*>(w_dev_->data()), g.data(here()),
                                               static_cast<int>(L), static_cast<int>(D), static_cast<int>(block_),
                                               static_cast<int>(d_gate_), scale_);
    check(hipGetLastError(), "gate_keys16");
}

void GateIntScore::run_dense_kernel(const GateKeys16& g, const SeerQuery& q, BlockScore& s) {
    const size_t N = g.dim(0), Dg = g.dim(1);
    s.resize({N});
    gate_int_score<<<(N + 3) / 4, 4 * kWave>>>(g.data(here()), q.field_data<int16_t>(2, here()), s.data(here()),
                                               static_cast<int>(N), static_cast<int>(Dg));
    check(hipGetLastError(), "gate_int_score");
}

}  // namespace seer
}  // namespace lib
}  // namespace heterollm
