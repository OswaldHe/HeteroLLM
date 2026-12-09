/**
 * @file rag_hip.cpp
 * @brief Native dense (HIP) kernels of BM25-RAG. Compiled with hipcc when HIP=1.
 *        Scoring: four lanes per document, one per interleaved partial sum of
 *        the functional definition (bit-identical scores); the query's
 *        distinct terms form a shared 65536-bit bitmap.
 *        Index building and prompt building: see the stages.
 */
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <numeric>

#include "../rag.h"

namespace heterollm {
namespace lib {
namespace rag {
namespace {

constexpr int kMaxOverflow = 64;

__global__ void bm25_score(const float* partial, const int32_t* terms, const int64_t* ptr, const int32_t* q, int Q,
                           float* out, int N) {
    __shared__ uint32_t bits[65536 / 32];
    __shared__ int32_t overflow[kMaxOverflow];
    __shared__ int n_overflow;
    for (int i = threadIdx.x; i < 65536 / 32; i += blockDim.x) bits[i] = 0;
    if (threadIdx.x == 0) n_overflow = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < Q; i += blockDim.x) {
        const int32_t t = q[i];
        if (t >= 0 && t < 65536) atomicOr(&bits[t >> 5], 1u << (t & 31));
        else {
            const int k = atomicAdd(&n_overflow, 1);
            if (k < kMaxOverflow) overflow[k] = t;
        }
    }
    __syncthreads();
    // Four lanes per document: lane j accumulates postings j, j + 4, ... (the
    // definition's interleaved partial sum j) with coalesced reads.
    const int gid = blockIdx.x * blockDim.x + threadIdx.x, d = gid / 4, j = gid % 4;
    const int n_over = min(n_overflow, kMaxOverflow);
    float acc = 0.0f;
    if (d < N) {
        for (int64_t e = ptr[d] + j; e < ptr[d + 1]; e += 4) {
            const int32_t t = terms[e];
            bool hit = false;
            if (t >= 0 && t < 65536) hit = (bits[t >> 5] >> (t & 31)) & 1u;
            else
                for (int k = 0; k < n_over; ++k) hit |= overflow[k] == t;
            if (hit) acc = __fadd_rn(acc, partial[e]);
        }
    }
    const int base = (threadIdx.x % 64) & ~3;  // the document's four lanes are in one wavefront
    const float a0 = __shfl(acc, base, 64), a1 = __shfl(acc, base + 1, 64), a2 = __shfl(acc, base + 2, 64),
                a3 = __shfl(acc, base + 3, 64);
    if (d < N && j == 0) out[d] = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw Error(std::string("HIP ") + what + ": " + hipGetErrorString(e));
}

/// Device array freed on scope exit.
template <typename T> struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) {
        if (n) check(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
    }
    ~Dev() {
        if (p) (void)hipFree(p);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

template <typename T> T load(const T* dev) {
    T v;
    check(hipMemcpy(&v, dev, sizeof(T), hipMemcpyDeviceToHost), "hipMemcpy");
    return v;
}

unsigned grid(size_t n) { return static_cast<unsigned>((n + 255) / 256); }

/// Runs a hipcub algorithm twice: size query, then with temporary storage.
template <typename F> void cub(F&& f, const char* what) {
    size_t bytes = 0;
    check(f(nullptr, bytes), what);
    Dev<char> tmp(bytes + 1);
    check(f(tmp.p, bytes), what);
}

// fp32 -> fp16 bits -> fp32 exactly like float_to_half_bits / half_bits_to_float.
__device__ float round_half(float f) {
    const uint32_t x = __float_as_uint(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    const uint32_t man = x & 0x7FFFFFu;
    uint32_t h;
    if (((x >> 23) & 0xFF) == 0xFF) h = sign | 0x7C00u | (man ? 0x200u : 0u);
    else if (exp <= 0) h = sign;
    else {
        h = (static_cast<uint32_t>(exp) << 10) | (man >> 13);
        const uint32_t rest = man & 0x1FFFu;
        if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
        h = h >= 0x7C00u ? (sign | 0x7C00u) : (sign | h);
    }
    const uint32_t hs = (h & 0x8000u) << 16, he = (h >> 10) & 0x1Fu, hm = h & 0x3FFu;
    uint32_t y = hs;
    if (he == 31) y |= 0x7F800000u | (hm << 13);
    else if (he != 0) y |= ((he + 112) << 23) | (hm << 13);
    return __uint_as_float(y);
}

__global__ void doc_of_tokens(const int64_t* off, int32_t* doc) {
    const int d = blockIdx.x;
    for (int64_t i = off[d] + threadIdx.x; i < off[d + 1]; i += blockDim.x) doc[i] = d;
}

// A (document, term) run starts at a document start or where the sorted term changes.
__global__ void run_starts(const int32_t* sorted, const int32_t* doc, const int64_t* off, int32_t* flag, size_t T) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < T) flag[i] = (static_cast<int64_t>(i) == off[doc[i]] || sorted[i] != sorted[i - 1]) ? 1 : 0;
}

__global__ void compact_runs(const int32_t* sorted, const int32_t* doc, const int32_t* flag, const int32_t* pos,
                             int32_t* term, int32_t* rdoc, int64_t* start, size_t T, int E) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i == 0) start[E] = static_cast<int64_t>(T);
    if (i >= T || !flag[i]) return;
    term[pos[i]] = sorted[i];
    rdoc[pos[i]] = doc[i];
    start[pos[i]] = static_cast<int64_t>(i);
}

__global__ void keep_runs(const int32_t* term, const int32_t* rdoc, int32_t* keep, int E, bool manual) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    const int32_t t = term[e];
    keep[e] = (!manual || (t >= 0 && t < 65536 && t % 16 == rdoc[e] % 16)) ? 1 : 0;
}

__global__ void write_postings(const int32_t* term, const int32_t* rdoc, const int64_t* start, const int32_t* keep,
                               const int32_t* kpos, const int32_t* uniq, const float* idf, int U, const int64_t* off,
                               float avgdl, float k1, float b, bool manual, float* partial, int32_t* terms,
                               uint8_t* counts, int E) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E || !keep[e]) return;
    const int32_t t = term[e];
    int lo = 0, hi = U;  // lower_bound over the sorted distinct terms
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (uniq[mid] < t) lo = mid + 1;
        else hi = mid;
    }
    const int64_t cnt = min(start[e + 1] - start[e], static_cast<int64_t>(255));
    const float f = static_cast<float>(cnt);
    const int p = kpos[e];
    terms[p] = t;
    counts[p] = static_cast<uint8_t>(cnt);
    // The functional definition's float operations in its order, without FMA contraction.
    if (manual) {
        const float tfw = __fmul_rn(__fmul_rn(f, __fadd_rn(k1, 1.0f)), __fdiv_rn(1.0f, __fadd_rn(f, k1)));
        partial[p] = __fmul_rn(idf[lo], tfw);
    } else {
        const int d = rdoc[e];
        const float dl = static_cast<float>(off[d + 1] - off[d]);
        const float norm = __fmul_rn(k1, __fadd_rn(__fadd_rn(1.0f, -b), __fdiv_rn(__fmul_rn(b, dl), avgdl)));
        partial[p] = round_half(__fdiv_rn(__fmul_rn(__fmul_rn(idf[lo], f), __fadd_rn(k1, 1.0f)), __fadd_rn(f, norm)));
    }
}

__global__ void doc_pointers(const int64_t* off, const int32_t* run_pos, const int32_t* kpos, int64_t* ptr, size_t N,
                             size_t T, int E, int nnz) {
    const size_t d = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d > N) return;
    const int e = off[d] < static_cast<int64_t>(T) ? run_pos[off[d]] : E;  // first run at or after the document
    ptr[d] = e < E ? kpos[e] : nnz;
}

__global__ void doc_spans(const int64_t* off, const int32_t* ids, int64_t* span, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    span[2 * i] = off[ids[i]];
    span[2 * i + 1] = off[ids[i] + 1];
}

__global__ void copy_docs(const int32_t* tok, const int64_t* span, const int64_t* dst, int32_t sep, int32_t* out) {
    const int i = blockIdx.x;
    const int64_t len = span[2 * i + 1] - span[2 * i];
    for (int64_t j = threadIdx.x; j < len; j += blockDim.x) out[dst[i] + j] = tok[span[2 * i] + j];
    if (threadIdx.x == 0) out[dst[i] + len] = sep;
}

// ---- 2-stage RAG reranker ----

rocblas_handle blas() {
    static thread_local rocblas_handle h = [] {
        rocblas_handle r;
        if (rocblas_create_handle(&r) != rocblas_status_success) throw Error("rocblas_create_handle failed");
        return r;
    }();
    return h;
}

/// Row-major C[M, N] = A[M, K] B[K, N] + beta C.
void gemm(const float* A, const float* B, float* C, int M, int K, int N, float beta) {
    const float one = 1.0f;
    if (rocblas_sgemm(blas(), rocblas_operation_none, rocblas_operation_none, N, M, K, &one, B, N, A, K, &beta, C, N) !=
        rocblas_status_success)
        throw Error("rocblas_sgemm(reranker) failed");
}

// x[c, t] = embed[token] + pos[t] for t < T_c (tokens = query, sep, document), 0 beyond.
__global__ void rerank_embed(const int32_t* tok, const int64_t* span, const int32_t* q, int nq, int32_t sep,
                             const int32_t* T, const float* embed, const float* pos, long long V, int L, int D, float* x) {
    const int c = blockIdx.x / L, t = blockIdx.x % L;
    float* row = x + static_cast<size_t>(blockIdx.x) * D;
    if (t >= T[c]) {
        for (int j = threadIdx.x; j < D; j += blockDim.x) row[j] = 0.0f;
        return;
    }
    const long long id = t < nq ? q[t] : (t == nq ? sep : tok[span[2 * c] + t - nq - 1]);
    const size_t e = static_cast<size_t>(((id % V) + V) % V);
    for (int j = threadIdx.x; j < D; j += blockDim.x) row[j] = embed[e * D + j] + pos[static_cast<size_t>(t) * D + j];
}

// One block per (candidate, position): softmax(q k^T / sqrt(D)) v over the candidate's T_c positions.
__global__ void rerank_attention(const float* qkv, const int32_t* T, int L, int D, float* a) {
    extern __shared__ float p[];  // [L]
    __shared__ float red[2];
    const int c = blockIdx.x / L, t = blockIdx.x % L, Tc = T[c];
    float* out = a + static_cast<size_t>(blockIdx.x) * D;
    if (t >= Tc) {
        for (int j = threadIdx.x; j < D; j += blockDim.x) out[j] = 0.0f;
        return;
    }
    const float* base = qkv + static_cast<size_t>(c) * L * 3 * D;
    const float* qt = base + static_cast<size_t>(t) * 3 * D;
    const float scale = 1.0f / sqrtf(static_cast<float>(D));
    for (int u = threadIdx.x; u < Tc; u += blockDim.x) {
        float dot = 0.0f;
        for (int j = 0; j < D; ++j) dot += qt[j] * base[static_cast<size_t>(u) * 3 * D + D + j];
        p[u] = dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY, sum = 0.0f;
        for (int u = 0; u < Tc; ++u) mx = fmaxf(mx, p[u]);
        for (int u = 0; u < Tc; ++u) sum += (p[u] = expf(p[u] - mx));
        red[0] = sum;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float acc = 0.0f;
        for (int u = 0; u < Tc; ++u) acc += p[u] / red[0] * base[static_cast<size_t>(u) * 3 * D + 2 * D + j];
        out[j] = acc;
    }
}

__global__ void relu_inplace(float* v, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) v[i] = fmaxf(v[i], 0.0f);
}

// One block per candidate: mean over its positions, dot with ws.
__global__ void rerank_pool(const float* f, const int32_t* T, const float* ws, int L, int D, float* score) {
    __shared__ float part[256];
    const int c = blockIdx.x, Tc = T[c];
    float acc = 0.0f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float pooled = 0.0f;
        for (int t = 0; t < Tc; ++t) pooled += f[(static_cast<size_t>(c) * L + t) * D + j];
        acc += pooled / static_cast<float>(Tc) * ws[j];
    }
    part[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) part[threadIdx.x] += part[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) score[c] = part[0];
}

}  // namespace

void RerankPromptBuilder::run_dense_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) {
    const int k = static_cast<int>(ids.numel());
    const int D = static_cast<int>(w_.d), L = static_cast<int>(w_.max_len), nq = static_cast<int>(q.numel());
    if (!dev_) {
        std::vector<float> all;
        for (auto* v : {&w_.embed, &w_.pos, &w_.wqkv, &w_.wo, &w_.w1, &w_.w2, &w_.ws}) all.insert(all.end(), v->begin(), v->end());
        dev_ = UnifiedRuntime::get().handler(Location::DENSE).allocate(all.size() * sizeof(float));
        dev_->write_from_host(all.data(), all.size() * sizeof(float));
    }
    const float* embed = static_cast<const float*>(dev_->data());
    const float* pos = embed + w_.embed.size();
    const float* wqkv = pos + w_.pos.size();
    const float* wo = wqkv + w_.wqkv.size();
    const float* w1 = wo + w_.wo.size();
    const float* w2 = w1 + w_.w1.size();
    const float* ws = w2 + w_.w2.size();
    Dev<int64_t> span(2 * static_cast<size_t>(k));
    std::vector<int64_t> hs(2 * static_cast<size_t>(k));
    if (k) {
        doc_spans<<<grid(k), 256>>>(c.field_data<int64_t>(1, here()), ids.data(here()), span.p, k);
        check(hipMemcpy(hs.data(), span.p, hs.size() * sizeof(int64_t), hipMemcpyDeviceToHost), "hipMemcpy");
    }
    std::vector<int32_t> hT(k);
    for (int i = 0; i < k; ++i) hT[i] = static_cast<int32_t>(std::min<int64_t>(L, nq + 1 + (hs[2 * i + 1] - hs[2 * i])));
    std::vector<float> hscore(k);
    if (k) {
        const size_t rows = static_cast<size_t>(k) * L;
        Dev<int32_t> T(k);
        Dev<float> x(rows * D), qkv(rows * 3 * D), a(rows * D), h(rows * D), f1(rows * 4 * D), f(rows * D), score(k);
        check(hipMemcpy(T.p, hT.data(), k * sizeof(int32_t), hipMemcpyHostToDevice), "hipMemcpy");
        rerank_embed<<<static_cast<unsigned>(rows), 64>>>(c.data(here()), span.p, q.data(here()), nq, sep_, T.p, embed, pos,
                                                         static_cast<long long>(w_.vocab), L, D, x.p);
        gemm(x.p, wqkv, qkv.p, static_cast<int>(rows), D, 3 * D, 0.0f);
        rerank_attention<<<static_cast<unsigned>(rows), 64, L * sizeof(float)>>>(qkv.p, T.p, L, D, a.p);
        check(hipMemcpy(h.p, x.p, rows * D * sizeof(float), hipMemcpyDeviceToDevice), "hipMemcpy");
        gemm(a.p, wo, h.p, static_cast<int>(rows), D, D, 1.0f);  // h = x + a Wo
        gemm(h.p, w1, f1.p, static_cast<int>(rows), D, 4 * D, 0.0f);
        relu_inplace<<<grid(rows * 4 * D), 256>>>(f1.p, rows * 4 * D);
        check(hipMemcpy(f.p, h.p, rows * D * sizeof(float), hipMemcpyDeviceToDevice), "hipMemcpy");
        gemm(f1.p, w2, f.p, static_cast<int>(rows), 4 * D, D, 1.0f);  // f = h + relu(h W1) W2
        rerank_pool<<<static_cast<unsigned>(k), 256>>>(f.p, T.p, ws, L, D, score.p);
        check(hipGetLastError(), "reranker");
        check(hipMemcpy(hscore.data(), score.p, k * sizeof(float), hipMemcpyDeviceToHost), "hipMemcpy");
    }
    std::vector<int> order(k);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return hscore[x] > hscore[y]; });
    const int keep = std::min(static_cast<int>(keep_), k);
    std::vector<int64_t> ks(2 * static_cast<size_t>(keep)), kd(static_cast<size_t>(keep));
    size_t total = 0;
    for (int i = 0; i < keep; ++i) {
        ks[2 * i] = hs[2 * order[i]];
        ks[2 * i + 1] = hs[2 * order[i] + 1];
        kd[i] = static_cast<int64_t>(total);
        total += static_cast<size_t>(ks[2 * i + 1] - ks[2 * i]) + 1;
    }
    out.resize({total + q.numel()});
    if (keep) {
        Dev<int64_t> sp(ks.size()), dst(kd.size());
        check(hipMemcpy(sp.p, ks.data(), ks.size() * sizeof(int64_t), hipMemcpyHostToDevice), "hipMemcpy");
        check(hipMemcpy(dst.p, kd.data(), kd.size() * sizeof(int64_t), hipMemcpyHostToDevice), "hipMemcpy");
        copy_docs<<<static_cast<unsigned>(keep), 256>>>(c.data(here()), sp.p, dst.p, sep_, out.data(here()));
        check(hipGetLastError(), "copy_docs");
    }
    hip_copy(out.data(here()) + total, q.data(here()), q.numel() * sizeof(int32_t));
    check(hipDeviceSynchronize(), "reranker");
}

void BM25IndexBuilder::run_dense_kernel(const Corpus& c, BM25Index& idx) {
    const size_t N = c.num_docs();
    const int32_t* tok = c.data(here());
    const int64_t* off = c.field_data<int64_t>(1, here());
    const bool manual = cfg_.manual();
    const size_t T = static_cast<size_t>(load(off + N));
    const float n_docs = manual ? static_cast<float>((N + 63) / 64 * 64) : static_cast<float>(N);
    const float avgdl = N ? static_cast<float>(T) / static_cast<float>(N) : 1.0f;

    // 1. Sort the tokens of every document; (document, term) runs.
    Dev<int32_t> sorted(T), doc(T), flag(T), run_pos(T);
    if (T) {
        cub([&](void* tmp, size_t& bytes) {
                return hipcub::DeviceSegmentedRadixSort::SortKeys(tmp, bytes, tok, sorted.p, static_cast<int>(T),
                                                                  static_cast<int>(N), off, off + 1);
            },
            "segmented sort");
        doc_of_tokens<<<static_cast<unsigned>(N), 256>>>(off, doc.p);
        run_starts<<<grid(T), 256>>>(sorted.p, doc.p, off, flag.p, T);
        cub([&](void* tmp, size_t& bytes) {
                return hipcub::DeviceScan::ExclusiveSum(tmp, bytes, flag.p, run_pos.p, static_cast<int>(T));
            },
            "scan runs");
    }
    const int E = T ? load(run_pos.p + T - 1) + load(flag.p + T - 1) : 0;
    Dev<int32_t> term(E), rdoc(E), keep(E), kpos(E), tsorted(E), uniq(E), dfc(E), nuniq(1);
    Dev<int64_t> start(static_cast<size_t>(E) + 1);
    compact_runs<<<grid(std::max<size_t>(T, 1)), 256>>>(sorted.p, doc.p, flag.p, run_pos.p, term.p, rdoc.p, start.p, T, E);
    check(hipGetLastError(), "compact_runs");

    // 2. Document frequency of every distinct term; idf on the host (one log per term).
    int U = 0;
    if (E) {
        cub([&](void* tmp, size_t& bytes) { return hipcub::DeviceRadixSort::SortKeys(tmp, bytes, term.p, tsorted.p, E); },
            "sort terms");
        cub([&](void* tmp, size_t& bytes) {
                return hipcub::DeviceRunLengthEncode::Encode(tmp, bytes, tsorted.p, uniq.p, dfc.p, nuniq.p, E);
            },
            "count terms");
        U = load(nuniq.p);
    }
    std::vector<int32_t> hu(U), hdf(U);
    check(hipMemcpy(hu.data(), uniq.p, U * sizeof(int32_t), hipMemcpyDeviceToHost), "hipMemcpy");
    check(hipMemcpy(hdf.data(), dfc.p, U * sizeof(int32_t), hipMemcpyDeviceToHost), "hipMemcpy");
    std::vector<float> hidf(U);
    for (int u = 0; u < U; ++u) {
        const float n_t = static_cast<float>(hdf[u]);
        hidf[u] = manual ? std::log((n_docs - n_t + 0.5f) * (1.0f / (n_t + 0.5f)))
                         : std::log(1.0f + (n_docs - n_t + 0.5f) / (n_t + 0.5f));
    }
    Dev<float> idf(U);
    check(hipMemcpy(idf.p, hidf.data(), U * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy");

    // 3. Kept runs (variant=manual: term = doc mod 16), their positions, the postings.
    int nnz = 0;
    if (E) {
        keep_runs<<<grid(E), 256>>>(term.p, rdoc.p, keep.p, E, manual);
        cub([&](void* tmp, size_t& bytes) { return hipcub::DeviceScan::ExclusiveSum(tmp, bytes, keep.p, kpos.p, E); },
            "scan kept");
        nnz = load(kpos.p + E - 1) + load(keep.p + E - 1);
    }
    idx.resize({static_cast<size_t>(nnz)});
    idx.resize_field<int32_t>(1, {static_cast<size_t>(nnz)});
    idx.resize_field<int64_t>(2, {N + 1});
    idx.resize_field<uint8_t>(3, {static_cast<size_t>(nnz)});
    idx.resize_field<int32_t>(4, {manual ? size_t{65536} : size_t{0}});
    if (E)
        write_postings<<<grid(E), 256>>>(term.p, rdoc.p, start.p, keep.p, kpos.p, uniq.p, idf.p, U, off, avgdl, cfg_.k1,
                                         cfg_.b, manual, idx.data(here()), idx.field_data<int32_t>(1, here()),
                                         idx.field_data<uint8_t>(3, here()), E);
    doc_pointers<<<grid(N + 1), 256>>>(off, run_pos.p, kpos.p, idx.field_data<int64_t>(2, here()), N, T, E, nnz);
    check(hipGetLastError(), "write_postings");
    if (manual) {
        std::vector<int32_t> dft(65536, 0);
        for (int u = 0; u < U; ++u)
            if (hu[u] >= 0 && hu[u] < 65536) dft[hu[u]] = hdf[u];
        check(hipMemcpy(idx.field_data<int32_t>(4, here()), dft.data(), dft.size() * sizeof(int32_t), hipMemcpyHostToDevice),
              "hipMemcpy");
    }
    check(hipDeviceSynchronize(), "bm25 index");
}

void PromptBuilder::run_dense_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) {
    const int k = static_cast<int>(ids.numel());
    Dev<int64_t> span(2 * static_cast<size_t>(k)), dst(static_cast<size_t>(k));
    std::vector<int64_t> hs(2 * static_cast<size_t>(k)), hd(static_cast<size_t>(k));
    if (k) {
        doc_spans<<<grid(k), 256>>>(c.field_data<int64_t>(1, here()), ids.data(here()), span.p, k);
        check(hipMemcpy(hs.data(), span.p, hs.size() * sizeof(int64_t), hipMemcpyDeviceToHost), "hipMemcpy");
    }
    size_t pos = 0;
    for (int i = 0; i < k; ++i) {
        hd[i] = static_cast<int64_t>(pos);
        pos += static_cast<size_t>(hs[2 * i + 1] - hs[2 * i]) + 1;
    }
    out.resize({pos + q.numel()});
    if (k) {
        check(hipMemcpy(dst.p, hd.data(), hd.size() * sizeof(int64_t), hipMemcpyHostToDevice), "hipMemcpy");
        copy_docs<<<static_cast<unsigned>(k), 256>>>(c.data(here()), span.p, dst.p, sep_, out.data(here()));
        check(hipGetLastError(), "copy_docs");
    }
    hip_copy(out.data(here()) + pos, q.data(here()), q.numel() * sizeof(int32_t));
}

void BM25Score::run_dense_kernel(const BM25Index& idx, const QueryTokens& q, DocScore& s) {
    const size_t N = idx.num_docs();
    s.resize({N});
    bm25_score<<<(4 * N + 255) / 256, 256>>>(idx.data(here()), idx.field_data<int32_t>(1, here()),
                                         idx.field_data<int64_t>(2, here()), q.data(here()), static_cast<int>(q.numel()),
                                         s.data(here()), static_cast<int>(N));
    if (hipGetLastError() != hipSuccess) throw Error("HIP bm25_score launch failed");
}

}  // namespace rag
}  // namespace lib
}  // namespace heterollm
