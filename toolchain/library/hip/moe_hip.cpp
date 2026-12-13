/**
 * @file moe_hip.cpp
 * @brief Native dense (HIP) kernels of the MoE pipeline. Compiled with hipcc
 *        when HIP=1. The router table and the grouped top-k are bit-identical
 *        to the functional definition (no FMA contraction); router scores and
 *        expert FFNs use the GPU's expf (within a few ulp).
 */
#include <hip/hip_runtime.h>

#include <cmath>

#include "../moe.h"

namespace heterollm {
namespace lib {
namespace moe {
namespace {

constexpr int kWave = 64;

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw Error(std::string("HIP ") + what + ": " + hipGetErrorString(e));
}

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

unsigned grid(size_t n, unsigned per = 256) { return static_cast<unsigned>((n + per - 1) / per); }

__device__ float sigmoid_dev(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x))); }

__device__ int16_t quant_dev(float v, float inv) {
    const int q = __float2int_rn(__fmul_rn(v, inv));  // round half to even, like lrintf
    return static_cast<int16_t>(min(32767, max(-32768, q)));
}

// Max |v| over n floats into *out (one block); float max is order-independent.
__global__ void abs_max(const float* v, size_t n, float* out) {
    __shared__ float sh[1024];
    float m = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, fabsf(v[i]));
    sh[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = sh[0];
}

__global__ void quantize_router(const float* g, size_t n, const float* mx, int16_t* out, float* scale_shift) {
    const float scale = *mx > 0.0f ? __fdiv_rn(*mx, 32767.0f) : 1.0f, inv = __fdiv_rn(1.0f, scale);
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = quant_dev(g[i], inv);
    if (i == 0) {
        scale_shift[0] = scale;
        scale_shift[1] = 0.0f;
    }
}

// One wavefront per (token, expert): exact int64 dot, then the dequantized sigmoid score.
__global__ void router_scores(const int16_t* x, const int16_t* g, const float* bias, const float* ss, const float* xs,
                              float* out, int N, int E, int H) {
    const int idx = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave, lane = threadIdx.x % kWave;
    if (idx >= N * E) return;
    const int t = idx / E, e = idx % E;
    long long acc = 0;
    for (int d = lane; d < H; d += kWave)
        acc += static_cast<int>(x[static_cast<size_t>(t) * H + d]) * static_cast<int>(g[static_cast<size_t>(e) * H + d]);
    for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_down(acc, off, kWave);
    if (lane == 0)
        out[idx] = __fadd_rn(sigmoid_dev(__fadd_rn(__fmul_rn(__fmul_rn(static_cast<float>(acc), *xs), ss[0]), ss[1])), bias[e]);
}

// One thread per token: insertion top-(k / G) per group, normalized weights.
__global__ void grouped_topk(const float* s, int32_t* ids, float* w, int N, int E, int K, int G, float route_scale) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;
    const int kg = K / G, Eg = E / G;
    int32_t* ti = ids + static_cast<size_t>(t) * K;
    float* tw = w + static_cast<size_t>(t) * K;
    for (int g = 0; g < G; ++g) {
        int32_t* gi = ti + g * kg;
        float* gw = tw + g * kg;
        for (int i = 0; i < kg; ++i) {
            gi[i] = g * Eg;
            gw[i] = -1e30f;
        }
        for (int e = g * Eg; e < (g + 1) * Eg; ++e) {
            const float v = s[static_cast<size_t>(t) * E + e];
            for (int i = 0; i < kg; ++i) {
                if (v > gw[i]) {
                    for (int j = kg - 1; j > i; --j) {
                        gi[j] = gi[j - 1];
                        gw[j] = gw[j - 1];
                    }
                    gi[i] = e;
                    gw[i] = v;
                    break;
                }
            }
        }
    }
    float wsum = 0.0f;
    for (int i = 0; i < kg; ++i)
        for (int g = 0; g < G; ++g)
            if (tw[g * kg + i] > -1e29f) wsum = __fadd_rn(wsum, tw[g * kg + i]);
    const float scale_w = wsum > 1e-12f ? __fdiv_rn(route_scale, wsum) : 0.0f;
    for (int i = 0; i < K; ++i) tw[i] = __fmul_rn(tw[i], scale_w);
}

__global__ void slot_map(const int32_t* expert_ids, int R, int E, int32_t* slot) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) slot[e] = -1;
    __syncthreads();  // single block (E <= 1024 checked by the caller)
    for (int r = threadIdx.x; r < R; r += blockDim.x) slot[expert_ids[r]] = r;
}

// One wavefront per (token, slot k, intermediate row): silu(f1) * f3 (0 for non-resident experts).
__global__ void ffn_inter(const int16_t* x, const int16_t* w1, const int16_t* w3, const int32_t* ids, const int32_t* slot,
                          const float* dq, const float* xs, float* inter, int N, int K, int I, int H) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * (blockDim.x / kWave) + threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    if (idx >= static_cast<size_t>(N) * K * I) return;
    const int r = static_cast<int>(idx % I);
    const size_t tk = idx / I;
    const int t = static_cast<int>(tk / K);
    const int rel = slot[ids[tk]];
    if (rel < 0) return;
    const int16_t* xt = x + static_cast<size_t>(t) * H;
    const int16_t* a = w1 + (static_cast<size_t>(rel) * I + r) * H;
    const int16_t* c = w3 + (static_cast<size_t>(rel) * I + r) * H;
    long long acc1 = 0, acc3 = 0;
    for (int d = lane; d < H; d += kWave) {
        acc1 += static_cast<int>(xt[d]) * static_cast<int>(a[d]);
        acc3 += static_cast<int>(xt[d]) * static_cast<int>(c[d]);
    }
    for (int off = kWave / 2; off > 0; off >>= 1) {
        acc1 += __shfl_down(acc1, off, kWave);
        acc3 += __shfl_down(acc3, off, kWave);
    }
    if (lane == 0) {
        const float f1 = __fadd_rn(__fmul_rn(__fmul_rn(static_cast<float>(acc1), dq[0]), *xs), dq[1]);
        const float f3 = __fadd_rn(__fmul_rn(__fmul_rn(static_cast<float>(acc3), dq[2]), *xs), dq[3]);
        inter[idx] = __fmul_rn(__fmul_rn(f1, sigmoid_dev(f1)), f3);
    }
}

// One block per (token, slot k): dynamic int16 quantization of the intermediate activations.
__global__ void ffn_quant(const float* inter, int16_t* iq, float* is, int I) {
    __shared__ float sh[256];
    const float* v = inter + static_cast<size_t>(blockIdx.x) * I;
    float m = 0.0f;
    for (int i = threadIdx.x; i < I; i += blockDim.x) m = fmaxf(m, fabsf(v[i]));
    sh[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float scale = sh[0] > 0.0f ? __fdiv_rn(sh[0], 32767.0f) : 1.0f, inv = __fdiv_rn(1.0f, scale);
    for (int i = threadIdx.x; i < I; i += blockDim.x) iq[static_cast<size_t>(blockIdx.x) * I + i] = quant_dev(v[i], inv);
    if (threadIdx.x == 0) is[blockIdx.x] = scale;
}

// One wavefront per (token, output row): sum over the selected resident experts, in order.
__global__ void ffn_out(const int16_t* iq, const float* is, const int16_t* w2, const int32_t* ids, const int32_t* slot,
                        const float* rw, const float* dq, float* y, int N, int K, int H, int I) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * (blockDim.x / kWave) + threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    if (idx >= static_cast<size_t>(N) * H) return;
    const int t = static_cast<int>(idx / H), r = static_cast<int>(idx % H);
    float out = 0.0f;
    for (int k = 0; k < K; ++k) {
        const size_t tk = static_cast<size_t>(t) * K + k;
        const int rel = slot[ids[tk]];
        if (rel < 0) continue;
        const int16_t* q = iq + tk * I;
        const int16_t* o = w2 + (static_cast<size_t>(rel) * H + r) * I;
        long long acc = 0;
        for (int c = lane; c < I; c += kWave) acc += static_cast<int>(q[c]) * static_cast<int>(o[c]);
        for (int off = kWave / 2; off > 0; off >>= 1) acc += __shfl_down(acc, off, kWave);
        acc = __shfl(acc, 0, kWave);
        out = __fadd_rn(out, __fmul_rn(rw[tk], __fadd_rn(__fmul_rn(__fmul_rn(static_cast<float>(acc), dq[4]), is[tk]), dq[5])));
    }
    if (lane == 0) y[idx] = out;
}

}  // namespace

void RouterQuantizer::run_dense_kernel(const ExpertBank& b, RouterTable& r) {
    const size_t E = b.experts(), H = b.hidden();
    r.resize({E, H});
    r.resize_field<float>(1, {E});
    r.resize_field<float>(2, {2});
    auto* mx = static_cast<float*>(scratch(0, sizeof(float)));
    abs_max<<<1, 1024>>>(b.field_data<float>(4, here()), E * H, mx);
    quantize_router<<<grid(E * H), 256>>>(b.field_data<float>(4, here()), E * H, mx, r.data(here()),
                                          r.field_data<float>(2, here()));
    check(hipGetLastError(), "quantize_router");
    hip_copy(r.field_data<float>(1, here()), b.field_data<float>(5, here()), E * sizeof(float));
}

void RouterScoring::run_dense_kernel(const RouterTable& r, const TokenBatch& x, RouterScore& s) {
    const size_t E = r.dim(0), H = r.dim(1), N = x.tokens();
    s.resize({N, E});
    router_scores<<<grid(N * E, 4), 4 * kWave>>>(x.field_data<int16_t>(1, here()), r.data(here()),
                                                 r.field_data<float>(1, here()), r.field_data<float>(2, here()),
                                                 x.field_data<float>(2, here()), s.data(here()), static_cast<int>(N),
                                                 static_cast<int>(E), static_cast<int>(H));
    check(hipGetLastError(), "router_scores");
}

void GroupedTopK::run_dense_kernel(const RouterScore& s, ExpertSel& sel) {
    const size_t N = s.dim(0), E = s.dim(1);
    if (E % groups_ != 0 || k_ / groups_ > E / groups_)
        throw TypeError("moe: experts must split into groups of at least top_k / groups");
    sel.resize({N, k_});
    sel.resize_field<float>(1, {N, k_});
    grouped_topk<<<grid(N, 64), 64>>>(s.data(here()), sel.data(here()), sel.field_data<float>(1, here()),
                                      static_cast<int>(N), static_cast<int>(E), static_cast<int>(k_),
                                      static_cast<int>(groups_), route_scale_);
    check(hipGetLastError(), "grouped_topk");
}

void ExpertFFN::run_dense_kernel(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) {
    const size_t H = b.hidden(), I = b.inter(), N = x.tokens(), K = sel.dim(1), E = b.experts(), R = b.resident();
    if (E > 1024) throw NotImplementedError("moe HIP kernels: at most 1024 experts");
    y.resize({N, H});
    auto* slot = static_cast<int32_t*>(scratch(0, E * sizeof(int32_t)));
    auto* inter = static_cast<float*>(scratch(1, N * K * I * sizeof(float)));
    auto* iq = static_cast<int16_t*>(scratch(2, N * K * I * sizeof(int16_t)));
    auto* is = static_cast<float*>(scratch(3, N * K * sizeof(float)));
    slot_map<<<1, 1024>>>(b.field_data<int32_t>(3, here()), static_cast<int>(R), static_cast<int>(E), slot);
    const float* dq = b.field_data<float>(6, here());
    const int32_t* ids = sel.data(here());
    check(hipMemset(inter, 0, N * K * I * sizeof(float)), "hipMemset");
    ffn_inter<<<grid(N * K * I, 4), 4 * kWave>>>(x.field_data<int16_t>(1, here()), b.data(here()),
                                                 b.field_data<int16_t>(1, here()), ids, slot, dq,
                                                 x.field_data<float>(2, here()), inter, static_cast<int>(N),
                                                 static_cast<int>(K), static_cast<int>(I), static_cast<int>(H));
    ffn_quant<<<static_cast<unsigned>(N * K), 256>>>(inter, iq, is, static_cast<int>(I));
    ffn_out<<<grid(N * H, 4), 4 * kWave>>>(iq, is, b.field_data<int16_t>(2, here()), ids, slot,
                                           sel.field_data<float>(1, here()), dq, y.data(here()), static_cast<int>(N),
                                           static_cast<int>(K), static_cast<int>(H), static_cast<int>(I));
    check(hipGetLastError(), "expert ffn");
}

}  // namespace moe
}  // namespace lib
}  // namespace heterollm
