/**
 * @file common.cpp
 * @brief Instrumentable reference helpers shared by the kernel library.
 */
#include "common.h"

#include <cmath>

namespace heterollm {
namespace lib {

void ref_topk(const float* score, size_t n, size_t k, int32_t* out) {
    // Bounded min-heap keyed by (score, -index): the root is the current k-th best.
    // Comparisons made inside std heap algorithms are counted through the comparator.
    auto worse = [score](int32_t a, int32_t b) {
        return score[a] > score[b] || (score[a] == score[b] && a < b);
    };
    std::vector<int32_t> heap;
    heap.reserve(k);
    for (size_t i = 0; i < n; ++i) {
        if (heap.size() < k) {
            heap.push_back(static_cast<int32_t>(i));
            std::push_heap(heap.begin(), heap.end(), worse);
        } else if (score[i] > score[heap.front()]) {
            std::pop_heap(heap.begin(), heap.end(), worse);
            heap.back() = static_cast<int32_t>(i);
            std::push_heap(heap.begin(), heap.end(), worse);
        }
    }
    std::sort(heap.begin(), heap.end(), worse);
    std::copy(heap.begin(), heap.end(), out);
}

size_t ref_threshold(const float* score, size_t n, float threshold, int32_t* out) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (score[i] >= threshold) {
            out[count] = static_cast<int32_t>(i);
            count++;
        }
    }
    return count;
}

void ref_softmax(float* x, size_t n) {
    float mx = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        mx = std::max(mx, x[i]);
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    for (size_t i = 0; i < n; ++i) {
        x[i] /= sum;
    }
}

void ref_attend_rows(const float* q, const float* keys, const float* values, size_t d, const int32_t* rows,
                     size_t nrows, float* out) {
    std::vector<float> logits(nrows);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    for (size_t j = 0; j < nrows; ++j) {
        float acc = 0.0f;
        for (size_t c = 0; c < d; ++c) {
            acc += q[c] * keys[rows[j] * d + c];
        }
        logits[j] = acc * scale;
    }
    ref_softmax(logits.data(), nrows);
    for (size_t c = 0; c < d; ++c) {
        out[c] = 0.0f;
    }
    for (size_t j = 0; j < nrows; ++j) {
        for (size_t c = 0; c < d; ++c) {
            out[c] += logits[j] * values[rows[j] * d + c];
        }
    }
}

std::vector<int32_t> block_rows(const int32_t* blocks, size_t nblocks, size_t block_size, size_t len) {
    std::vector<int32_t> sorted(blocks, blocks + nblocks);
    std::sort(sorted.begin(), sorted.end());
    std::vector<int32_t> rows;
    for (int32_t b : sorted)
        for (size_t r = static_cast<size_t>(b) * block_size; r < std::min(len, (static_cast<size_t>(b) + 1) * block_size); ++r)
            rows.push_back(static_cast<int32_t>(r));
    return rows;
}

}  // namespace lib
}  // namespace heterollm
