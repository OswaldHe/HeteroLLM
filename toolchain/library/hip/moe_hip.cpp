/**
 * @file moe_hip.cpp
 * @brief Native dense (HIP) kernels of the MoE pipeline. Compiled with hipcc
 *        when HIP=1. The router table and the grouped top-k are bit-identical
 *        to the functional definition (no FMA contraction); router scores and
 *        expert FFNs use the GPU's expf (within a few ulp).
 */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../moe.h"

namespace heterollm {
namespace lib {
namespace moe {
namespace {

constexpr int kWave = 64;

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw Error(std::string("HIP ") + what + ": " + hipGetErrorString(e));
}

/// HETEROLLM_MOE_SPLIT_VERBOSE: per call, the grouped kernel's chunks by size class and its time,
/// and the split's choice with its predicted and measured sides, on stderr (synchronizes the GPU).
bool split_verbose() {
    static const bool v = std::getenv("HETEROLLM_MOE_SPLIT_VERBOSE") != nullptr;
    return v;
}

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void* scratch(int slot, size_t bytes) {
    static thread_local void* ptr[16] = {};
    static thread_local size_t cap[16] = {};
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

// ---- grouped expert FFN (ffn="grouped"): the call's (token, expert) pairs are sorted by resident
// expert into chunks of up to kP. One lane per weight row streams the row once (16-byte loads)
// for every pair of its chunk, whose int16 activations sit in LDS (broadcast reads). The dot
// products run in FP64: every product (|.| <= 2^30) and partial sum (< 2^53) is an integer that
// FP64 holds exactly, so they equal ffn_inter's / ffn_out's int64 sums; the float operations
// after them are those of ffn_inter / ffn_quant / ffn_out, so the outputs are bitwise the same.
// Each block covers a slice of the dot product; ffn_g_act / ffn_g_out add the slices in int64. ----
constexpr int kP = 16;            // pairs per chunk
constexpr int kWaves = 4;         // wavefronts per block

__device__ inline void unpack4(const int2 v, double (&o)[4]) {
    o[0] = static_cast<double>(static_cast<int16_t>(v.x & 0xffff));
    o[1] = static_cast<double>(static_cast<int16_t>(static_cast<unsigned>(v.x) >> 16));
    o[2] = static_cast<double>(static_cast<int16_t>(v.y & 0xffff));
    o[3] = static_cast<double>(static_cast<int16_t>(static_cast<unsigned>(v.y) >> 16));
}

__device__ inline double wave_sum(double v) {  // exact: integer values below 2^53
    for (int off = kWave / 2; off > 0; off >>= 1) v += __shfl_down(v, off, kWave);
    return v;
}

// grid (chunk of this class, row block of I, slice of H): part1/3[slice][pair][row]. A wavefront
// takes RPW rows; its lanes read 4 consecutive weights each (coalesced), the chunk's NP token
// rows come from LDS, and each (row, pair) sum ends in one wavefront reduction.
template <int NP, int RPW>
__global__ void ffn_g_w13(const int16_t* x, const int16_t* w1, const int16_t* w3, const int32_t* chunks,
                          const int32_t* class_chunks, const int32_t* pair_tk, int K, int I, int H, int slice, int P,
                          long long* part1, long long* part3) {
    extern __shared__ int16_t xl[];  // [NP][slice]
    const int ci = class_chunks[blockIdx.x];
    const int rel = chunks[3 * ci], p0 = chunks[3 * ci + 1], np = chunks[3 * ci + 2];
    const int s = static_cast<int>(blockIdx.z), h0 = s * slice, hn = min(slice, H - h0);
    for (int i = threadIdx.x; i < NP * slice; i += blockDim.x) {
        const int p = i / slice, d = i % slice;
        xl[i] = (p < np && d < hn) ? x[static_cast<size_t>(pair_tk[p0 + p] / K) * H + h0 + d] : int16_t(0);
    }
    __syncthreads();
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    const int r0 = (static_cast<int>(blockIdx.y) * kWaves + wave) * RPW;
    const int16_t* a[RPW];
    const int16_t* c[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int r = min(r0 + q, I - 1);
        a[q] = w1 + (static_cast<size_t>(rel) * I + r) * H + h0;
        c[q] = w3 + (static_cast<size_t>(rel) * I + r) * H + h0;
    }
    double s1[RPW][NP], s3[RPW][NP];
#pragma unroll
    for (int q = 0; q < RPW; ++q)
#pragma unroll
        for (int p = 0; p < NP; ++p) s1[q][p] = s3[q][p] = 0.0;
    for (int col = lane * 4; col < hn; col += 4 * kWave) {
        double wa[RPW][4], wc[RPW][4];
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            unpack4(*reinterpret_cast<const int2*>(a[q] + col), wa[q]);
            unpack4(*reinterpret_cast<const int2*>(c[q] + col), wc[q]);
        }
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            double xv[4];
            unpack4(*reinterpret_cast<const int2*>(xl + p * slice + col), xv);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s1[q][p] = fma(xv[j], wa[q][j], s1[q][p]);
                    s3[q][p] = fma(xv[j], wc[q][j], s3[q][p]);
                }
        }
    }
#pragma unroll
    for (int q = 0; q < RPW; ++q)
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const double v1 = wave_sum(s1[q][p]), v3 = wave_sum(s3[q][p]);
            if (lane == 0 && p < np && r0 + q < I) {
                const size_t o = (static_cast<size_t>(s) * P + p0 + p) * I + r0 + q;
                part1[o] = static_cast<long long>(v1);
                part3[o] = static_cast<long long>(v3);
            }
        }
}

constexpr int kRowsPerBlock = 256;  // ffn_g_*_rows: one row per lane

__device__ inline void unpack8(const int4 v, double (&o)[8]) {
    const int w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i] = static_cast<double>(static_cast<int16_t>(w[i] & 0xffff));
        o[2 * i + 1] = static_cast<double>(static_cast<int16_t>(static_cast<unsigned>(w[i]) >> 16));
    }
}

// Chunks of 8-16 pairs: one lane per weight row (16-byte loads along the row, no cross-lane
// reduction); grid (chunk of this class, block of kRowsPerBlock rows of I, slice of H).
template <int NP>
__global__ void ffn_g_w13_rows(const int16_t* x, const int16_t* w1, const int16_t* w3, const int32_t* chunks,
                          const int32_t* class_chunks, const int32_t* pair_tk, int K, int I, int H, int slice, int P,
                          long long* part1, long long* part3) {
    extern __shared__ int16_t xl[];  // [NP][slice]
    const int ci = class_chunks[blockIdx.x];
    const int rel = chunks[3 * ci], p0 = chunks[3 * ci + 1], np = chunks[3 * ci + 2];
    const int s = static_cast<int>(blockIdx.z), h0 = s * slice, hn = min(slice, H - h0);
    for (int i = threadIdx.x; i < NP * slice; i += blockDim.x) {
        const int p = i / slice, d = i % slice;
        xl[i] = (p < np && d < hn) ? x[static_cast<size_t>(pair_tk[p0 + p] / K) * H + h0 + d] : int16_t(0);
    }
    __syncthreads();
    const int r = static_cast<int>(blockIdx.y) * kRowsPerBlock + static_cast<int>(threadIdx.x);
    if (r >= I) return;
    const int16_t* a = w1 + (static_cast<size_t>(rel) * I + r) * H + h0;
    const int16_t* c = w3 + (static_cast<size_t>(rel) * I + r) * H + h0;
    double s1[NP], s3[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) s1[p] = s3[p] = 0.0;
    for (int d = 0; d < hn; d += 8) {
        double wa[8], wc[8];
        unpack8(*reinterpret_cast<const int4*>(a + d), wa);
        unpack8(*reinterpret_cast<const int4*>(c + d), wc);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            double xv[8];
            unpack8(*reinterpret_cast<const int4*>(xl + p * slice + d), xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s1[p] = fma(xv[j], wa[j], s1[p]);
                s3[p] = fma(xv[j], wc[j], s3[p]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < NP; ++p)
        if (p < np) {
            const size_t o = (static_cast<size_t>(s) * P + p0 + p) * I + r;
            part1[o] = static_cast<long long>(s1[p]);
            part3[o] = static_cast<long long>(s3[p]);
        }
}

// Chunks of 8-16 pairs, W2 rows: as ffn_g_w13_rows.
template <int NP>
__global__ void ffn_g_w2_rows(const int16_t* iq, const int16_t* w2, const int32_t* chunks, const int32_t* class_chunks,
                         const int32_t* pair_tk, int I, int H, int slice, int P, long long* part2) {
    extern __shared__ int16_t ql[];  // [NP][slice]
    const int ci = class_chunks[blockIdx.x];
    const int rel = chunks[3 * ci], p0 = chunks[3 * ci + 1], np = chunks[3 * ci + 2];
    const int s = static_cast<int>(blockIdx.z), i0 = s * slice, in = min(slice, I - i0);
    for (int i = threadIdx.x; i < NP * slice; i += blockDim.x) {
        const int p = i / slice, c = i % slice;
        ql[i] = (p < np && c < in) ? iq[static_cast<size_t>(pair_tk[p0 + p]) * I + i0 + c] : int16_t(0);
    }
    __syncthreads();
    const int h = static_cast<int>(blockIdx.y) * kRowsPerBlock + static_cast<int>(threadIdx.x);
    if (h >= H) return;
    const int16_t* o = w2 + (static_cast<size_t>(rel) * H + h) * I + i0;
    double s2[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) s2[p] = 0.0;
    for (int c = 0; c < in; c += 8) {
        double wv[8];
        unpack8(*reinterpret_cast<const int4*>(o + c), wv);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            double qv[8];
            unpack8(*reinterpret_cast<const int4*>(ql + p * slice + c), qv);
#pragma unroll
            for (int j = 0; j < 8; ++j) s2[p] = fma(qv[j], wv[j], s2[p]);
        }
    }
#pragma unroll
    for (int p = 0; p < NP; ++p)
        if (p < np) part2[(static_cast<size_t>(s) * P + p0 + p) * H + h] = static_cast<long long>(s2[p]);
}

// One thread per (pair, intermediate row): the slices' sums, then silu(f1) * f3 as ffn_inter.
__global__ void ffn_g_act(const long long* part1, const long long* part3, const int32_t* slices_of,
                          const int32_t* pair_tk, const float* dq, const float* xs, float* inter, int P, int I) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(P) * I) return;
    const int pos = static_cast<int>(i / I), r = static_cast<int>(i % I);
    long long a1 = 0, a3 = 0;
    for (int s = 0; s < slices_of[2 * pos]; ++s) {
        a1 += part1[static_cast<size_t>(s) * P * I + i];
        a3 += part3[static_cast<size_t>(s) * P * I + i];
    }
    const float f1 = __fadd_rn(__fmul_rn(__fmul_rn(static_cast<float>(a1), dq[0]), *xs), dq[1]);
    const float f3 = __fadd_rn(__fmul_rn(__fmul_rn(static_cast<float>(a3), dq[2]), *xs), dq[3]);
    inter[static_cast<size_t>(pair_tk[pos]) * I + r] = __fmul_rn(__fmul_rn(f1, sigmoid_dev(f1)), f3);
}

// One block per pair: ffn_quant of that pair's (token, slot).
__global__ void ffn_g_quant(const float* inter, const int32_t* pair_tk, int16_t* iq, float* is, int I) {
    __shared__ float sh[256];
    const size_t tk = static_cast<size_t>(pair_tk[blockIdx.x]);
    const float* v = inter + tk * I;
    float m = 0.0f;
    for (int i = threadIdx.x; i < I; i += blockDim.x) m = fmaxf(m, fabsf(v[i]));
    sh[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float scale = sh[0] > 0.0f ? __fdiv_rn(sh[0], 32767.0f) : 1.0f, inv = __fdiv_rn(1.0f, scale);
    for (int i = threadIdx.x; i < I; i += blockDim.x) iq[tk * I + i] = quant_dev(v[i], inv);
    if (threadIdx.x == 0) is[tk] = scale;
}

// grid (chunk of this class, row block of H, slice of I): part2[slice][pair][output row], laid
// out as ffn_g_w13.
template <int NP, int RPW>
__global__ void ffn_g_w2(const int16_t* iq, const int16_t* w2, const int32_t* chunks, const int32_t* class_chunks,
                         const int32_t* pair_tk, int I, int H, int slice, int P, long long* part2) {
    extern __shared__ int16_t ql[];  // [NP][slice]
    const int ci = class_chunks[blockIdx.x];
    const int rel = chunks[3 * ci], p0 = chunks[3 * ci + 1], np = chunks[3 * ci + 2];
    const int s = static_cast<int>(blockIdx.z), i0 = s * slice, in = min(slice, I - i0);
    for (int i = threadIdx.x; i < NP * slice; i += blockDim.x) {
        const int p = i / slice, c = i % slice;
        ql[i] = (p < np && c < in) ? iq[static_cast<size_t>(pair_tk[p0 + p]) * I + i0 + c] : int16_t(0);
    }
    __syncthreads();
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    const int r0 = (static_cast<int>(blockIdx.y) * kWaves + wave) * RPW;
    const int16_t* o[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) o[q] = w2 + (static_cast<size_t>(rel) * H + min(r0 + q, H - 1)) * I + i0;
    double s2[RPW][NP];
#pragma unroll
    for (int q = 0; q < RPW; ++q)
#pragma unroll
        for (int p = 0; p < NP; ++p) s2[q][p] = 0.0;
    for (int col = lane * 4; col < in; col += 4 * kWave) {
        double wv[RPW][4];
#pragma unroll
        for (int q = 0; q < RPW; ++q) unpack4(*reinterpret_cast<const int2*>(o[q] + col), wv[q]);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            double qv[4];
            unpack4(*reinterpret_cast<const int2*>(ql + p * slice + col), qv);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int j = 0; j < 4; ++j) s2[q][p] = fma(qv[j], wv[q][j], s2[q][p]);
        }
    }
#pragma unroll
    for (int q = 0; q < RPW; ++q)
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const double v = wave_sum(s2[q][p]);
            if (lane == 0 && p < np && r0 + q < H) part2[(static_cast<size_t>(s) * P + p0 + p) * H + r0 + q] = static_cast<long long>(v);
        }
}

// One thread per (token, output row): the sum over the selected resident experts in order, as ffn_out.
__global__ void ffn_g_out(const long long* part2, const int32_t* slices_of, const int32_t* pos_of, const float* is, const float* rw,
                          const float* dq, float* y, int N, int K, int H, int P) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(N) * H) return;
    const int t = static_cast<int>(idx / H), h = static_cast<int>(idx % H);
    float out = 0.0f;
    for (int k = 0; k < K; ++k) {
        const size_t tk = static_cast<size_t>(t) * K + k;
        const int pos = pos_of[tk];
        if (pos < 0) continue;
        long long acc = 0;
        for (int s = 0; s < slices_of[2 * pos + 1]; ++s) acc += part2[(static_cast<size_t>(s) * P + pos) * H + h];
        out = __fadd_rn(out, __fmul_rn(rw[tk], __fadd_rn(__fmul_rn(__fmul_rn(static_cast<float>(acc), dq[4]), is[tk]), dq[5])));
    }
    y[idx] = out;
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

void ExpertFFN::run_grouped_(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) {
    const size_t H = b.hidden(), I = b.inter(), N = x.tokens(), K = sel.dim(1), E = b.experts();
    if (H % 8 || I % 8) throw NotImplementedError("moe grouped FFN: hidden and inter must be multiples of 8");
    y.resize({N, H});
    if (N == 0) return;
    if (slot_version_ != b.version()) {  // global expert id -> resident slot
        const auto ids = b.field_to_vector<int32_t>(3);
        slot_host_.assign(E, -1);
        for (size_t r = 0; r < ids.size(); ++r) slot_host_.at(static_cast<size_t>(ids[r])) = static_cast<int32_t>(r);
        slot_version_ = b.version();
    }
    // The call's (token, slot k) pairs with a resident expert, sorted by expert, in chunks of up
    // to kP; chunks by size class (1, 2, 4, 8, 16 pairs) for the kernels' unrolled pair loops.
    std::vector<int32_t> sel_ids(N * K), pos_of(N * K, -1), pair_tk, chunks;
    check(hipMemcpy(sel_ids.data(), sel.data(here()), N * K * sizeof(int32_t), hipMemcpyDeviceToHost), "ids D2H");
    std::vector<std::vector<int32_t>> by_rel(b.resident());
    for (size_t tk = 0; tk < N * K; ++tk) {
        const int rel = slot_host_.at(static_cast<size_t>(sel_ids[tk]));
        if (rel >= 0 && (skip_slot_.empty() || !skip_slot_[static_cast<size_t>(rel)]))
            by_rel[static_cast<size_t>(rel)].push_back(static_cast<int32_t>(tk));
    }
    constexpr int kClasses[5] = {1, 2, 4, 8, 16};
    std::vector<int32_t> by_class[5];
    for (size_t rel = 0; rel < by_rel.size(); ++rel)
        for (size_t i = 0; i < by_rel[rel].size(); i += kP) {
            const size_t n = std::min<size_t>(kP, by_rel[rel].size() - i);
            int cl = 0;
            while (kClasses[cl] < static_cast<int>(n)) ++cl;
            by_class[cl].push_back(static_cast<int32_t>(chunks.size() / 3));
            chunks.push_back(static_cast<int32_t>(rel));
            chunks.push_back(static_cast<int32_t>(pair_tk.size()));
            chunks.push_back(static_cast<int32_t>(n));
            for (size_t j = 0; j < n; ++j) {
                pos_of[static_cast<size_t>(by_rel[rel][i + j])] = static_cast<int32_t>(pair_tk.size());
                pair_tk.push_back(by_rel[rel][i + j]);
            }
        }
    const size_t P = pair_tk.size(), C = chunks.size() / 3;
    const double t0 = split_verbose() ? (check(hipDeviceSynchronize(), "sync"), now_us()) : 0.0;
    struct Report {
        double t0;
        size_t n[5];
        ~Report() {
            if (!split_verbose()) return;
            (void)hipDeviceSynchronize();
            std::fprintf(stderr, "moe grouped: chunks %zu/%zu/%zu/%zu/%zu (1/2/4/8/16) %.1f us\n", n[0], n[1], n[2], n[3],
                         n[4], now_us() - t0);
        }
    } report{t0, {by_class[0].size(), by_class[1].size(), by_class[2].size(), by_class[3].size(), by_class[4].size()}};
    if (P == 0) {  // no selected expert is resident: zero output
        check(hipMemset(y.data(here()), 0, N * H * sizeof(float)), "hipMemset");
        return;
    }
    // nothing to share: the per-pair kernels are faster (they run every resident pair: not when
    // some run elsewhere)
    if (P == 1 && skip_slot_.empty()) return run_pairs_(b, sel, x, y);
    std::vector<int32_t> class_list;
    size_t class_off[6] = {0};
    for (int cl = 0; cl < 5; ++cl) {
        class_list.insert(class_list.end(), by_class[cl].begin(), by_class[cl].end());
        class_off[cl + 1] = class_list.size();
    }
    auto* d_pos = static_cast<int32_t*>(scratch(4, N * K * sizeof(int32_t)));
    auto* d_tk = static_cast<int32_t*>(scratch(5, P * sizeof(int32_t)));
    auto* d_chunks = static_cast<int32_t*>(scratch(6, chunks.size() * sizeof(int32_t)));
    auto* d_class = static_cast<int32_t*>(scratch(10, class_list.size() * sizeof(int32_t)));
    check(hipMemcpy(d_pos, pos_of.data(), N * K * sizeof(int32_t), hipMemcpyHostToDevice), "pos H2D");
    check(hipMemcpy(d_tk, pair_tk.data(), P * sizeof(int32_t), hipMemcpyHostToDevice), "pairs H2D");
    check(hipMemcpy(d_chunks, chunks.data(), chunks.size() * sizeof(int32_t), hipMemcpyHostToDevice), "chunks H2D");
    check(hipMemcpy(d_class, class_list.data(), class_list.size() * sizeof(int32_t), hipMemcpyHostToDevice), "classes H2D");
    // Per size class: rows per wavefront and dot-product slices (the class's token rows in LDS,
    // at most 32 KB); each pair adds its class's slices (slices_of: W1/W3, W2).
    constexpr int kRpw[5] = {4, 4, 4, 2, 1};
    auto slices = [](size_t len, int np) {
        const size_t cap = static_cast<size_t>(16384 / np), S = (len + cap - 1) / cap;
        const size_t sl = ((len + S - 1) / S + 255) / 256 * 256;
        return std::pair<size_t, size_t>{std::min(sl, len), (len + std::min(sl, len) - 1) / std::min(sl, len)};
    };
    size_t S1max = 1, S2max = 1;
    std::vector<int32_t> slices_of(2 * P);
    for (int cl = 0; cl < 5; ++cl) {
        const size_t s1 = slices(H, kClasses[cl]).second, s2 = slices(I, kClasses[cl]).second;
        for (size_t i = class_off[cl]; i < class_off[cl + 1]; ++i) {
            const int ci = class_list[i];
            for (int j = 0; j < chunks[3 * ci + 2]; ++j) {
                slices_of[2 * static_cast<size_t>(chunks[3 * ci + 1] + j)] = static_cast<int32_t>(s1);
                slices_of[2 * static_cast<size_t>(chunks[3 * ci + 1] + j) + 1] = static_cast<int32_t>(s2);
            }
            S1max = std::max(S1max, s1);
            S2max = std::max(S2max, s2);
        }
    }
    auto* d_slices = static_cast<int32_t*>(scratch(11, 2 * P * sizeof(int32_t)));
    check(hipMemcpy(d_slices, slices_of.data(), 2 * P * sizeof(int32_t), hipMemcpyHostToDevice), "slices H2D");
    auto* part1 = static_cast<long long*>(scratch(7, S1max * P * I * sizeof(long long)));
    auto* part3 = static_cast<long long*>(scratch(8, S1max * P * I * sizeof(long long)));
    auto* part2 = static_cast<long long*>(scratch(9, S2max * P * H * sizeof(long long)));
    auto* inter = static_cast<float*>(scratch(1, N * K * I * sizeof(float)));
    auto* iq = static_cast<int16_t*>(scratch(2, N * K * I * sizeof(int16_t)));
    auto* is = static_cast<float*>(scratch(3, N * K * sizeof(float)));
    const float* dq = b.field_data<float>(6, here());
    const float* xs = x.field_data<float>(2, here());
    const int16_t* xq = x.field_data<int16_t>(1, here());
    const int16_t *w1 = b.data(here()), *w3 = b.field_data<int16_t>(1, here()), *w2 = b.field_data<int16_t>(2, here());
    const int iK = static_cast<int>(K), iI = static_cast<int>(I), iH = static_cast<int>(H), iP = static_cast<int>(P);
    const int threads = kWaves * kWave;
    for (int cl = 0; cl < 5; ++cl) {
        const unsigned n = static_cast<unsigned>(class_off[cl + 1] - class_off[cl]);
        if (!n) continue;
        const int32_t* list = d_class + class_off[cl];
        const auto [sl, S] = slices(H, kClasses[cl]);
        const unsigned rows = static_cast<unsigned>(kWaves * kRpw[cl]);
        const dim3 g(n, static_cast<unsigned>((I + rows - 1) / rows), static_cast<unsigned>(S));
        const dim3 gr(n, static_cast<unsigned>((I + kRowsPerBlock - 1) / kRowsPerBlock), static_cast<unsigned>(S));
        const size_t lds = static_cast<size_t>(kClasses[cl]) * sl * sizeof(int16_t);
        const int isl = static_cast<int>(sl);
        switch (cl) {
            case 0: ffn_g_w13<1, 4><<<g, threads, lds>>>(xq, w1, w3, d_chunks, list, d_tk, iK, iI, iH, isl, iP, part1, part3); break;
            case 1: ffn_g_w13<2, 4><<<g, threads, lds>>>(xq, w1, w3, d_chunks, list, d_tk, iK, iI, iH, isl, iP, part1, part3); break;
            case 2: ffn_g_w13<4, 4><<<g, threads, lds>>>(xq, w1, w3, d_chunks, list, d_tk, iK, iI, iH, isl, iP, part1, part3); break;
            case 3: ffn_g_w13_rows<8><<<gr, kRowsPerBlock, lds>>>(xq, w1, w3, d_chunks, list, d_tk, iK, iI, iH, isl, iP, part1, part3); break;
            default: ffn_g_w13_rows<16><<<gr, kRowsPerBlock, lds>>>(xq, w1, w3, d_chunks, list, d_tk, iK, iI, iH, isl, iP, part1, part3); break;
        }
    }
    ffn_g_act<<<grid(P * I), 256>>>(part1, part3, d_slices, d_tk, dq, xs, inter, iP, iI);
    ffn_g_quant<<<static_cast<unsigned>(P), 256>>>(inter, d_tk, iq, is, iI);
    for (int cl = 0; cl < 5; ++cl) {
        const unsigned n = static_cast<unsigned>(class_off[cl + 1] - class_off[cl]);
        if (!n) continue;
        const int32_t* list = d_class + class_off[cl];
        const auto [sl, S] = slices(I, kClasses[cl]);
        const unsigned rows = static_cast<unsigned>(kWaves * kRpw[cl]);
        const dim3 g(n, static_cast<unsigned>((H + rows - 1) / rows), static_cast<unsigned>(S));
        const dim3 gr(n, static_cast<unsigned>((H + kRowsPerBlock - 1) / kRowsPerBlock), static_cast<unsigned>(S));
        const size_t lds = static_cast<size_t>(kClasses[cl]) * sl * sizeof(int16_t);
        const int isl = static_cast<int>(sl);
        switch (cl) {
            case 0: ffn_g_w2<1, 4><<<g, threads, lds>>>(iq, w2, d_chunks, list, d_tk, iI, iH, isl, iP, part2); break;
            case 1: ffn_g_w2<2, 4><<<g, threads, lds>>>(iq, w2, d_chunks, list, d_tk, iI, iH, isl, iP, part2); break;
            case 2: ffn_g_w2<4, 4><<<g, threads, lds>>>(iq, w2, d_chunks, list, d_tk, iI, iH, isl, iP, part2); break;
            case 3: ffn_g_w2_rows<8><<<gr, kRowsPerBlock, lds>>>(iq, w2, d_chunks, list, d_tk, iI, iH, isl, iP, part2); break;
            default: ffn_g_w2_rows<16><<<gr, kRowsPerBlock, lds>>>(iq, w2, d_chunks, list, d_tk, iI, iH, isl, iP, part2); break;
        }
    }
    ffn_g_out<<<grid(N * H), 256>>>(part2, d_slices, d_pos, is, sel.field_data<float>(1, here()), dq, y.data(here()),
                                     static_cast<int>(N), iK, iH, iP);
    check(hipGetLastError(), "grouped expert ffn");
}

void ExpertFFN::run_dense_kernel(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) {
    if (fpga_) run_split_(b, sel, x, y);
    else if (grouped_) run_grouped_(b, sel, x, y);
    else run_pairs_(b, sel, x, y);
}

#ifdef HETEROLLM_WITH_TAPA
__global__ void gather_rows(const int16_t* x, const int32_t* rows, size_t n, size_t H, int16_t* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n * H) out[i] = x[static_cast<size_t>(rows[i / H]) * H + i % H];
}

__global__ void add_rows(float* y, const float* a, const int32_t* rows, size_t n, size_t H) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n * H) y[static_cast<size_t>(rows[i / H]) * H + i % H] += a[i];
}

namespace {
double split_env(const char* name, double def) {
    const char* e = std::getenv(name);
    return e ? std::atof(e) : def;
}

// The grouped kernel's time model (us): a call's fixed time, then per chunk by size class
// (1, 2, 4, 8, 16 tokens), HETEROLLM_MOE_SPLIT_GPU_CHUNK_US = "c0,a1,a2,a4,a8,a16". Default:
// fitted on the MI210 (7168 x 2048 experts, 32 resident, 60 calls of 1 ... 1024 tokens; within 14%).
const std::array<double, 6>& gpu_chunk_us() {
    static const std::array<double, 6> c = [] {
        std::array<double, 6> v{150, 72, 100, 160, 390, 345};
        if (const char* e = std::getenv("HETEROLLM_MOE_SPLIT_GPU_CHUNK_US")) {
            const char* q = e;
            for (double& x : v) {
                char* end = nullptr;
                x = std::strtod(q, &end);
                if (end == q) break;
                q = *end == ',' ? end + 1 : end;
            }
        }
        return v;
    }();
    return c;
}

// The GPU's time for one expert's n tokens (its chunks), without the call's fixed time.
double gpu_expert_us(size_t n) {
    const auto& c = gpu_chunk_us();
    constexpr size_t kSize[5] = {1, 2, 4, 8, 16};
    double us = c[5] * static_cast<double>(n / 16);
    if (const size_t r = n % 16) {
        int cl = 0;
        while (kSize[cl] < r) ++cl;
        us += c[1 + cl];
    }
    return us;
}
}  // namespace

void ExpertFFN::run_split_(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) {
    const size_t H = b.hidden(), N = x.tokens(), K = sel.dim(1), E = b.experts(), R = b.resident();
    y.resize({N, H});
    if (N == 0) return;
    if (slot_version_ != b.version()) {
        const auto ids = b.field_to_vector<int32_t>(3);
        slot_host_.assign(E, -1);
        for (size_t r = 0; r < ids.size(); ++r) slot_host_.at(static_cast<size_t>(ids[r])) = static_cast<int32_t>(r);
        slot_version_ = b.version();
    }
    std::vector<int32_t> ids(N * K);
    std::vector<float> rw(N * K);
    check(hipMemcpy(ids.data(), sel.data(here()), N * K * sizeof(int32_t), hipMemcpyDeviceToHost), "ids D2H");
    check(hipMemcpy(rw.data(), sel.field_data<float>(1, here()), N * K * sizeof(float), hipMemcpyDeviceToHost), "w D2H");
    std::vector<size_t> n_of(R, 0);
    size_t pairs = 0;
    for (size_t tk = 0; tk < N * K; ++tk) {
        const int rel = slot_host_.at(static_cast<size_t>(ids[tk]));
        if (rel >= 0) ++n_of[static_cast<size_t>(rel)], ++pairs;
    }
    // Experts to the FPGA, most GPU time saved per FPGA pass first, while that shortens the slower
    // side (both sides run at once), each side's model scaled by its measured / predicted time.
    static const double fp = split_env("HETEROLLM_MOE_SPLIT_PASS_US", 480.0),
                        f0 = split_env("HETEROLLM_MOE_SPLIT_FIXED_US", 150.0),
                        ft = split_env("HETEROLLM_MOE_SPLIT_TOKEN_US", 5.0),
                        h0 = split_env("HETEROLLM_MOE_SPLIT_HOST_US", 100.0),
                        ht = split_env("HETEROLLM_MOE_SPLIT_HOST_TOKEN_US", 3.5);
    static const bool adapt = split_env("HETEROLLM_MOE_SPLIT_ADAPT", 1.0) != 0.0;
    const size_t P = FpgaGroupedFFN::tokens_per_pass();
    auto passes_of = [&](size_t n) { return (n + P - 1) / P; };
    std::vector<size_t> order;
    for (size_t r = 0; r < R; ++r)
        if (n_of[r]) order.push_back(r);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t c) {
        return gpu_expert_us(n_of[a]) / static_cast<double>(passes_of(n_of[a])) >
               gpu_expert_us(n_of[c]) / static_cast<double>(passes_of(n_of[c]));
    });
    double g_raw = gpu_chunk_us()[0];
    for (size_t r : order) g_raw += gpu_expert_us(n_of[r]);
    skip_slot_.assign(R, 0);
    // Taken while the slower side shortens; then the best of those steps, counting the host's own
    // time around both sides (gathering the FPGA's rows, adding them back: HOST_US + HOST_TOKEN_US a
    // token), against the GPU alone.
    struct Step {
        size_t r, on_fpga, passes;
        double f, g, total;
    };
    std::vector<Step> taken;
    size_t on_fpga = 0, x_fpga = 0, passes = 0;
    double f_raw = 0.0;
    const double g_all = g_raw;
    // HETEROLLM_MOE_SPLIT_FORCE = k: the first k experts of the order go to the FPGA (calibration)
    static const int force = static_cast<int>(split_env("HETEROLLM_MOE_SPLIT_FORCE", -1.0));
    for (size_t r : order) {
        const double f2 = f0 + fp * static_cast<double>(passes + passes_of(n_of[r])) +
                          ft * static_cast<double>(on_fpga + n_of[r]);  // tokens: at most one a pair
        const double g2 = x_fpga + 1 == order.size() ? 0.0 : g_raw - gpu_expert_us(n_of[r]);
        const bool take = force >= 0 ? static_cast<int>(x_fpga) < force
                                     : std::max(kf_ * f2, kg_ * g2) < std::max(kf_ * f_raw, kg_ * g_raw);
        if (!take) continue;
        f_raw = f2;
        g_raw = g2;
        on_fpga += n_of[r];
        ++x_fpga;
        passes += passes_of(n_of[r]);
        taken.push_back({r, on_fpga, passes, f_raw, g_raw,
                         std::max(kf_ * f_raw, kg_ * g_raw) + h0 + ht * static_cast<double>(on_fpga)});
    }
    size_t keep = taken.size();  // forced: all of them
    if (force < 0) {
        double best = kg_ * g_all;
        keep = 0;
        for (size_t i = 0; i < taken.size(); ++i)
            if (taken[i].total < best) best = taken[i].total, keep = i + 1;
    }
    on_fpga = keep ? taken[keep - 1].on_fpga : 0;
    passes = keep ? taken[keep - 1].passes : 0;
    f_raw = keep ? taken[keep - 1].f : 0.0;
    g_raw = keep ? taken[keep - 1].g : g_all;
    x_fpga = keep;
    for (size_t i = 0; i < keep; ++i) skip_slot_[taken[i].r] = 1;
    last_split_ = {on_fpga, pairs};
    if (!on_fpga) {
        skip_slot_.clear();
        return run_grouped_(b, sel, x, y);
    }
    // The FPGA's tokens: their rows only, gathered on the GPU (pairs refer to them in order).
    std::vector<int32_t> ftok, fidx(N, -1);
    std::vector<FpgaGroupedFFN::Pair> fp_pairs;
    for (size_t t = 0; t < N; ++t)
        for (size_t k = 0; k < K; ++k) {
            const int rel = slot_host_.at(static_cast<size_t>(ids[t * K + k]));
            if (rel < 0 || !skip_slot_[static_cast<size_t>(rel)]) continue;
            if (fidx[t] < 0) {
                fidx[t] = static_cast<int32_t>(ftok.size());
                ftok.push_back(static_cast<int32_t>(t));
            }
            fp_pairs.push_back({fidx[t], rel, rw[t * K + k]});
        }
    const size_t NF = ftok.size();
    const double t_start = now_us();
    auto* d_ftok = static_cast<int32_t*>(scratch(13, NF * sizeof(int32_t)));
    auto* d_fx = static_cast<int16_t*>(scratch(14, NF * H * sizeof(int16_t)));
    check(hipMemcpy(d_ftok, ftok.data(), NF * sizeof(int32_t), hipMemcpyHostToDevice), "rows H2D");
    gather_rows<<<grid(NF * H), 256>>>(x.field_data<int16_t>(1, here()), d_ftok, NF, H, d_fx);
    check(hipGetLastError(), "gather rows");
    if (fx_.size() < NF * H) fx_.resize(NF * H);
    if (fy_.size() < NF * H) fy_.resize(NF * H);
    float xs = 0.0f;
    check(hipMemcpy(fx_.data(), d_fx, NF * H * sizeof(int16_t), hipMemcpyDeviceToHost), "x D2H");
    check(hipMemcpy(&xs, x.field_data<float>(2, here()), sizeof(float), hipMemcpyDeviceToHost), "xs D2H");
    std::exception_ptr err;
    double t_fpga = 0.0, t_gpu = 0.0;
    std::thread fpga_thread([&] {
        try {
            const double t = now_us();
            fpga_->run(b, fx_.data(), xs, NF, fp_pairs, fy_.data());
            t_fpga = now_us() - t;
        } catch (...) {
            err = std::current_exception();
        }
    });
    try {
        const double t = now_us();
        run_grouped_(b, sel, x, y);  // the other experts
        check(hipDeviceSynchronize(), "sync");
        t_gpu = now_us() - t;
    } catch (...) {
        fpga_thread.join();
        skip_slot_.clear();
        throw;
    }
    fpga_thread.join();
    skip_slot_.clear();
    if (err) std::rethrow_exception(err);
    auto* d_fy = static_cast<float*>(scratch(15, NF * H * sizeof(float)));
    check(hipMemcpy(d_fy, fy_.data(), NF * H * sizeof(float), hipMemcpyHostToDevice), "FPGA rows H2D");
    add_rows<<<grid(NF * H), 256>>>(y.data(here()), d_fy, d_ftok, NF, H);
    check(hipGetLastError(), "split expert ffn");
    if (adapt) {  // the models' error, averaged (a side that ran; not a call 3x off, e.g. a weight upload)
        auto upd = [](double& k, double meas, double pred) {
            const double r = pred > 0.0 ? meas / pred : 0.0;
            if (r > 0.0 && r < 3.0 * k && r > k / 3.0) k = std::min(3.0, std::max(1.0 / 3.0, 0.7 * k + 0.3 * r));
        };
        upd(kf_, t_fpga, f_raw);
        if (g_raw > 0.0) upd(kg_, t_gpu, g_raw);
    }
    if (split_verbose()) {
        check(hipDeviceSynchronize(), "sync");
        std::fprintf(stderr,
                     "moe split: N %zu pairs %zu experts %zu | fpga %zu experts %zu pairs %zu tokens %zu passes "
                     "pred %.0f us meas %.0f us | gpu pred %.0f us meas %.0f us | total %.0f us | k %.2f %.2f\n",
                     N, pairs, order.size(), x_fpga, on_fpga, NF, passes, f_raw, t_fpga, g_raw, t_gpu,
                     now_us() - t_start, kf_, kg_);
    }
}
#else
void ExpertFFN::run_split_(const ExpertBank&, const ExpertSel&, const TokenBatch&, MoEOutput&) {
    throw NotImplementedError("moe: ffn=split needs a build with TAPA=1");
}
#endif

void ExpertFFN::run_pairs_(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) {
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
