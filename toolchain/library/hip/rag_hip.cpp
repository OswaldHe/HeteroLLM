/**
 * @file rag_hip.cpp
 * @brief Native dense (HIP) BM25 scoring. Compiled with hipcc when HIP=1.
 *        One thread per document; the query's distinct terms form a shared
 *        65536-bit bitmap; additions follow the 4-way interleaving of the
 *        functional definition, so scores are bit-identical to it.
 */
#include <hip/hip_runtime.h>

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
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N) return;
    const int n_over = min(n_overflow, kMaxOverflow);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int64_t e = ptr[d]; e < ptr[d + 1]; ++e) {
        const int32_t t = terms[e];
        bool hit = false;
        if (t >= 0 && t < 65536) hit = (bits[t >> 5] >> (t & 31)) & 1u;
        else
            for (int k = 0; k < n_over; ++k) hit |= overflow[k] == t;
        if (hit) acc[(e - ptr[d]) % 4] = __fadd_rn(acc[(e - ptr[d]) % 4], partial[e]);
    }
    out[d] = __fadd_rn(__fadd_rn(acc[0], acc[1]), __fadd_rn(acc[2], acc[3]));
}

}  // namespace

void BM25Score::run_dense_kernel(const BM25Index& idx, const QueryTokens& q, DocScore& s) {
    const size_t N = idx.num_docs();
    s.resize({N});
    bm25_score<<<(N + 255) / 256, 256>>>(idx.data(here()), idx.field_data<int32_t>(1, here()),
                                         idx.field_data<int64_t>(2, here()), q.data(here()), static_cast<int>(q.numel()),
                                         s.data(here()), static_cast<int>(N));
    if (hipGetLastError() != hipSuccess) throw Error("HIP bm25_score launch failed");
}

}  // namespace rag
}  // namespace lib
}  // namespace heterollm
