/**
 * @file moe_hip.cpp
 * @brief Native dense (HIP) kernels of the MoE pipeline. Compiled with hipcc
 *        when HIP=1. The router table and the grouped top-k are bit-identical
 *        to the functional definition (no FMA contraction); router scores use
 *        the GPU's expf (within a few ulp); expert FFNs are fp32 GEMMs (rocBLAS)
 *        on tokens grouped by expert (within float rounding).
 */
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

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

rocblas_handle blas() {
    static thread_local rocblas_handle h = [] {
        rocblas_handle r;
        if (rocblas_create_handle(&r) != rocblas_status_success) throw Error("rocblas_create_handle failed");
        return r;
    }();
    return h;
}

/// Row-major C[n, m] = A[n, k] W[m, k]^T (W row-major), i.e. column-major C^T = W^T' A^T'.
void gemm_nt(const float* A, const float* W, float* C, int n, int m, int k) {
    const float one = 1.0f, zero = 0.0f;
    if (rocblas_sgemm(blas(), rocblas_operation_transpose, rocblas_operation_none, m, n, k, &one, W, k, A, k, &zero, C, m) !=
        rocblas_status_success)
        throw Error("rocblas_sgemm(moe) failed");
}

__global__ void int16_to_float(const int16_t* in, float* out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = static_cast<float>(in[i]);
}

// [W1_r; W3_r] of every resident expert r: [R, 2I, H].
__global__ void stack_w13(const int16_t* w1, const int16_t* w3, float* out, size_t R, size_t I, size_t H) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= R * 2 * I * H) return;
    const size_t r = i / (2 * I * H), row = (i / H) % (2 * I), col = i % H;
    out[i] = static_cast<float>(row < I ? w1[(r * I + row) * H + col] : w3[(r * I + row - I) * H + col]);
}

// Row p of the grouped batch: token pair_tok[p]'s int16 hidden state as floats.
__global__ void gather_x(const int16_t* x, const int32_t* pair_tok, float* xg, int P, int H) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(P) * H) return;
    xg[i] = static_cast<float>(x[static_cast<size_t>(pair_tok[i / H]) * H + i % H]);
}

// One block per pair: silu(f1) f3 from [f1 | f3] sums, then the dynamic int16 quantization (as floats).
__global__ void swiglu_quant(const float* g13, const float* dq, const float* xs, float* iq, float* is, int I) {
    __shared__ float sh[256];
    const float* g = g13 + static_cast<size_t>(blockIdx.x) * 2 * I;
    float* q = iq + static_cast<size_t>(blockIdx.x) * I;
    float m = 0.0f;
    for (int r = threadIdx.x; r < I; r += blockDim.x) {
        const float f1 = g[r] * dq[0] * *xs + dq[1], f3 = g[I + r] * dq[2] * *xs + dq[3];
        q[r] = f1 * sigmoid_dev(f1) * f3;
        m = fmaxf(m, fabsf(q[r]));
    }
    sh[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float scale = sh[0] > 0.0f ? __fdiv_rn(sh[0], 32767.0f) : 1.0f, inv = __fdiv_rn(1.0f, scale);
    for (int r = threadIdx.x; r < I; r += blockDim.x) q[r] = static_cast<float>(quant_dev(q[r], inv));
    if (threadIdx.x == 0) is[blockIdx.x] = scale;
}

// y[t, h] = sum over t's selected resident experts, in selection order, of w (f2 dq4 is + dq5).
__global__ void combine(const float* f2, const float* is, const int32_t* pair_of, const float* rw, const float* dq,
                        float* y, int N, int K, int H) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * H) return;
    const int t = static_cast<int>(i / H), h = static_cast<int>(i % H);
    float out = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int p = pair_of[t * K + k];
        if (p >= 0) out += rw[t * K + k] * (f2[static_cast<size_t>(p) * H + h] * dq[4] * is[p] + dq[5]);
    }
    y[i] = out;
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
    if (b.version() != version_) {  // fp32 copies of the resident weights, kept until the bank changes
        auto& dev = UnifiedRuntime::get().handler(Location::DENSE);
        w13_ = dev.allocate(R * 2 * I * H * sizeof(float));
        w2_ = dev.allocate(R * H * I * sizeof(float));
        stack_w13<<<grid(R * 2 * I * H), 256>>>(b.data(here()), b.field_data<int16_t>(1, here()),
                                                 static_cast<float*>(w13_->data()), R, I, H);
        int16_to_float<<<grid(R * H * I), 256>>>(b.field_data<int16_t>(2, here()), static_cast<float*>(w2_->data()), R * H * I);
        check(hipGetLastError(), "moe weights");
        std::vector<int32_t> ids(R);
        check(hipMemcpy(ids.data(), b.field_data<int32_t>(3, here()), R * sizeof(int32_t), hipMemcpyDeviceToHost), "hipMemcpy");
        slot_.assign(E, -1);
        for (size_t r = 0; r < R; ++r) slot_.at(static_cast<size_t>(ids[r])) = static_cast<int32_t>(r);
        version_ = b.version();
    }
    y.resize({N, H});
    // Group the (token, slot) pairs by resident expert.
    std::vector<int32_t> sel_ids(N * K);
    check(hipMemcpy(sel_ids.data(), sel.data(here()), sel_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost), "hipMemcpy");
    std::vector<std::vector<int32_t>> by_expert(R);
    for (size_t tk = 0; tk < N * K; ++tk) {
        const int32_t r = slot_.at(static_cast<size_t>(sel_ids[tk]));
        if (r >= 0) by_expert[r].push_back(static_cast<int32_t>(tk));
    }
    std::vector<int32_t> pair_tok, pair_of(N * K, -1), start(R + 1, 0);
    for (size_t r = 0; r < R; ++r) {
        start[r] = static_cast<int32_t>(pair_tok.size());
        for (int32_t tk : by_expert[r]) {
            pair_of[tk] = static_cast<int32_t>(pair_tok.size());
            pair_tok.push_back(tk / static_cast<int32_t>(K));
        }
    }
    start[R] = static_cast<int32_t>(pair_tok.size());
    const int P = static_cast<int>(pair_tok.size());
    auto* d_pair_of = static_cast<int32_t*>(scratch(0, N * K * sizeof(int32_t)));
    check(hipMemcpy(d_pair_of, pair_of.data(), N * K * sizeof(int32_t), hipMemcpyHostToDevice), "hipMemcpy");
    float* f2 = nullptr;
    float* is = nullptr;
    if (P > 0) {
        // One scratch block: pair tokens | xg [P, H] | g13 [P, 2I] | iq [P, I] | f2 [P, H] | is [P].
        const size_t floats = static_cast<size_t>(P) * (H + 2 * I + I + H + 1);
        auto* base = static_cast<char*>(scratch(1, P * sizeof(int32_t) + floats * sizeof(float) + 256));
        auto* d_tok = reinterpret_cast<int32_t*>(base);
        float* xg = reinterpret_cast<float*>(base + ((P * sizeof(int32_t) + 255) / 256) * 256);
        float* g13 = xg + static_cast<size_t>(P) * H;
        float* iq = g13 + static_cast<size_t>(P) * 2 * I;
        f2 = iq + static_cast<size_t>(P) * I;
        is = f2 + static_cast<size_t>(P) * H;
        check(hipMemcpy(d_tok, pair_tok.data(), P * sizeof(int32_t), hipMemcpyHostToDevice), "hipMemcpy");
        gather_x<<<grid(static_cast<size_t>(P) * H), 256>>>(x.field_data<int16_t>(1, here()), d_tok, xg, P, static_cast<int>(H));
        const float* w13 = static_cast<const float*>(w13_->data());
        const float* w2 = static_cast<const float*>(w2_->data());
        for (size_t r = 0; r < R; ++r) {
            const int n = start[r + 1] - start[r];
            if (n == 0) continue;
            gemm_nt(xg + static_cast<size_t>(start[r]) * H, w13 + r * 2 * I * H, g13 + static_cast<size_t>(start[r]) * 2 * I, n,
                    static_cast<int>(2 * I), static_cast<int>(H));
        }
        swiglu_quant<<<static_cast<unsigned>(P), 256>>>(g13, b.field_data<float>(6, here()), x.field_data<float>(2, here()),
                                                        iq, is, static_cast<int>(I));
        for (size_t r = 0; r < R; ++r) {
            const int n = start[r + 1] - start[r];
            if (n == 0) continue;
            gemm_nt(iq + static_cast<size_t>(start[r]) * I, w2 + r * H * I, f2 + static_cast<size_t>(start[r]) * H, n,
                    static_cast<int>(H), static_cast<int>(I));
        }
    }
    combine<<<grid(N * H), 256>>>(f2, is, d_pair_of, sel.field_data<float>(1, here()), b.field_data<float>(6, here()),
                                  y.data(here()), static_cast<int>(N), static_cast<int>(K), static_cast<int>(H));
    check(hipGetLastError(), "expert ffn");
}

}  // namespace moe
}  // namespace lib
}  // namespace heterollm
