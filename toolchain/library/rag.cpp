/**
 * @file rag.cpp
 * @brief BM25-RAG functional definition and registration.
 */
#include "rag.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <map>
#include <unordered_map>

namespace heterollm {
namespace lib {
namespace rag {

BM25Config BM25Config::from(const runtime::Params& p) {
    BM25Config c;
    c.variant = p.gets("variant", c.variant);
    if (c.variant != "precomputed" && c.variant != "manual")
        throw FormatError("bm25_rag: variant must be 'precomputed' or 'manual'");
    c.k1 = static_cast<float>(p.get("k1", c.k1));
    c.b = static_cast<float>(p.get("b", c.b));
    c.top_k = static_cast<size_t>(p.geti("top_k", static_cast<int64_t>(c.top_k)));
    c.sep = static_cast<int32_t>(p.geti("sep_token", c.sep));
    return c;
}

QueryTermSet::QueryTermSet(const int32_t* q, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const int32_t t = q[i];
        if (t >= 0 && t < 65536) bits[t >> 6] |= uint64_t{1} << (t & 63);
        else if (!contains(t)) overflow.push_back(t);
    }
}

void BM25IndexBuilder::run_ref_kernel(const Corpus& c, BM25Index& idx) {
    const size_t N = c.num_docs();
    const int32_t* tok = c.data(here());
    const int64_t* off = c.field_data<int64_t>(1, here());
    std::vector<std::map<int32_t, int32_t>> tf(N);  // sorted terms per document
    std::unordered_map<int32_t, int32_t> df;
    for (size_t d = 0; d < N; ++d) {
        for (int64_t t = off[d]; t < off[d + 1]; ++t) {
            tf[d][tok[t]]++;
        }
        for (auto& kv : tf[d]) {
            df[kv.first]++;
        }
    }
    const bool manual = cfg_.manual();
    auto kept = [&](size_t d, int32_t t) { return !manual || (t >= 0 && t < 65536 && t % 16 == int32_t(d % 16)); };
    size_t nnz = 0;
    for (size_t d = 0; d < N; ++d) {
        for (auto& kv : tf[d]) {
            nnz += kept(d, kv.first);
        }
    }
    idx.resize({nnz});
    idx.resize_field<int32_t>(1, {nnz});
    idx.resize_field<int64_t>(2, {N + 1});
    idx.resize_field<uint8_t>(3, {nnz});
    idx.resize_field<int32_t>(4, {manual ? size_t{65536} : size_t{0}});
    float* partial = idx.data(here());
    int32_t* terms = idx.field_data<int32_t>(1, here());
    int64_t* ptr = idx.field_data<int64_t>(2, here());
    uint8_t* counts = idx.field_data<uint8_t>(3, here());
    if (manual) {
        int32_t* dft = idx.field_data<int32_t>(4, here());
        std::fill(dft, dft + 65536, 0);
        for (auto& kv : df) {
            if (kv.first >= 0 && kv.first < 65536) {
                dft[kv.first] = kv.second;
            }
        }
    }
    const float n_docs = manual ? static_cast<float>((N + 63) / 64 * 64) : static_cast<float>(N);
    const float avgdl = N ? static_cast<float>(off[N]) / static_cast<float>(N) : 1.0f;
    size_t pos = 0;
    ptr[0] = 0;
    for (size_t d = 0; d < N; ++d) {
        const float dl = static_cast<float>(off[d + 1] - off[d]);
        for (auto& kv : tf[d]) {
            if (!kept(d, kv.first)) continue;
            const float n_t = static_cast<float>(df[kv.first]);
            const float f = static_cast<float>(std::min(kv.second, 255));
            terms[pos] = kv.first;
            counts[pos] = static_cast<uint8_t>(std::min(kv.second, 255));
            if (manual) {
                // Same float operations as the kernel: reciprocal-multiply, logf.
                const float idf = std::log((n_docs - n_t + 0.5f) * (1.0f / (n_t + 0.5f)));
                const float tfw = f * (cfg_.k1 + 1.0f) * (1.0f / (f + cfg_.k1));
                partial[pos] = idf * tfw;
            } else {
                const float idf = std::log(1.0f + (n_docs - n_t + 0.5f) / (n_t + 0.5f));
                const float norm = cfg_.k1 * (1.0f - cfg_.b + cfg_.b * dl / avgdl);
                partial[pos] = half_bits_to_float(float_to_half_bits(idf * f * (cfg_.k1 + 1.0f) / (f + norm)));
            }
            pos++;
        }
        ptr[d + 1] = static_cast<int64_t>(pos);
    }
}

void BM25Score::run_ref_kernel(const BM25Index& idx, const QueryTokens& q, DocScore& s) {
    const size_t N = idx.num_docs();
    s.resize({N});
    const float* partial = idx.data(here());
    const int32_t* terms = idx.field_data<int32_t>(1, here());
    const int64_t* ptr = idx.field_data<int64_t>(2, here());
    const QueryTermSet query(q.data(here()), q.numel());
    float* out = s.data(here());
    for (size_t d = 0; d < N; ++d) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t e = ptr[d]; e < ptr[d + 1]; ++e) {
            if (query.contains(terms[e])) {
                acc[(e - ptr[d]) % 4] += partial[e];
            }
        }
        out[d] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
}

void PromptBuilder::run_ref_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) {
    const int32_t* tok = c.data(here());
    const int64_t* off = c.field_data<int64_t>(1, here());
    const int32_t* sel = ids.data(here());
    size_t total = q.numel();
    for (size_t i = 0; i < ids.numel(); ++i) {
        total += static_cast<size_t>(off[sel[i] + 1] - off[sel[i]]) + 1;
    }
    out.resize({total});
    int32_t* o = out.data(here());
    size_t pos = 0;
    for (size_t i = 0; i < ids.numel(); ++i) {
        for (int64_t t = off[sel[i]]; t < off[sel[i] + 1]; ++t) {
            o[pos++] = tok[t];
        }
        o[pos++] = sep_;
    }
    for (size_t j = 0; j < q.numel(); ++j) {
        o[pos++] = q.data(here())[j];
    }
    HL_PERF_READ_BYTES(c, (total - q.numel()) * sizeof(int32_t));
}

RerankWeights RerankWeights::from(const runtime::Params& p) {
    RerankWeights w;
    w.vocab = static_cast<size_t>(p.geti("vocab", 30000)) + 1;  // token ids 1..vocab
    w.d = static_cast<size_t>(p.geti("rerank_d", 64));
    w.max_len = static_cast<size_t>(p.geti("rerank_len", 128));
    const uint64_t seed = static_cast<uint64_t>(p.geti("seed", 0)) + 31;
    const float sd = 1.0f / std::sqrt(static_cast<float>(w.d));
    w.embed = p.array_or_random("rerank_embed", {w.vocab, w.d}, seed, 1.0f);
    w.pos = p.array_or_random("rerank_pos", {w.max_len, w.d}, seed + 1, 0.1f);
    w.wqkv = p.array_or_random("rerank_wqkv", {w.d, 3 * w.d}, seed + 2, sd);
    w.wo = p.array_or_random("rerank_wo", {w.d, w.d}, seed + 3, sd);
    w.w1 = p.array_or_random("rerank_w1", {w.d, 4 * w.d}, seed + 4, sd);
    w.w2 = p.array_or_random("rerank_w2", {4 * w.d, w.d}, seed + 5, 0.5f * sd);
    w.ws = p.array_or_random("rerank_ws", {w.d}, seed + 6, sd);
    return w;
}

size_t RerankWeights::floats() const {
    return embed.size() + pos.size() + wqkv.size() + wo.size() + w1.size() + w2.size() + ws.size();
}

namespace {
/// C[M, N] += A[M, K] B[K, N] (row-major).
void ref_matmul_acc(const float* A, const float* B, float* C, size_t M, size_t K, size_t N) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            for (size_t j = 0; j < N; ++j) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}
}  // namespace

float ref_rerank_score(const RerankWeights& w, const int32_t* q, size_t nq, const int32_t* doc, size_t nd, int32_t sep) {
    const size_t D = w.d, T = std::min(w.max_len, nq + 1 + nd);
    std::vector<int32_t> tok(T);
    for (size_t t = 0; t < T; ++t) {
        tok[t] = t < nq ? q[t] : (t == nq ? sep : doc[t - nq - 1]);
    }
    std::vector<float> x(T * D), qkv(T * 3 * D, 0.0f), a(T * D, 0.0f), h(T * D), f1(T * 4 * D, 0.0f), att(T);
    const int64_t V = static_cast<int64_t>(w.vocab);
    for (size_t t = 0; t < T; ++t) {
        const size_t row = static_cast<size_t>(((tok[t] % V) + V) % V);
        for (size_t j = 0; j < D; ++j) {
            x[t * D + j] = w.embed[row * D + j] + w.pos[t * D + j];
        }
    }
    ref_matmul_acc(x.data(), w.wqkv.data(), qkv.data(), T, D, 3 * D);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (size_t t = 0; t < T; ++t) {
        float mx = -INFINITY;
        for (size_t u = 0; u < T; ++u) {
            float dot = 0.0f;
            for (size_t j = 0; j < D; ++j) {
                dot += qkv[t * 3 * D + j] * qkv[u * 3 * D + D + j];
            }
            att[u] = dot * scale;
            mx = std::max(mx, att[u]);
        }
        float sum = 0.0f;
        for (size_t u = 0; u < T; ++u) {
            att[u] = std::exp(att[u] - mx);
            sum += att[u];
        }
        for (size_t u = 0; u < T; ++u) {
            for (size_t j = 0; j < D; ++j) {
                a[t * D + j] += att[u] / sum * qkv[u * 3 * D + 2 * D + j];
            }
        }
    }
    h = x;
    ref_matmul_acc(a.data(), w.wo.data(), h.data(), T, D, D);  // h = x + a Wo
    ref_matmul_acc(h.data(), w.w1.data(), f1.data(), T, D, 4 * D);
    for (auto& v : f1) {
        v = std::max(v, 0.0f);
    }
    std::vector<float> f = h;
    ref_matmul_acc(f1.data(), w.w2.data(), f.data(), T, 4 * D, D);  // f = h + relu(h W1) W2
    float score = 0.0f;
    for (size_t j = 0; j < D; ++j) {
        float pooled = 0.0f;
        for (size_t t = 0; t < T; ++t) {
            pooled += f[t * D + j];
        }
        score += pooled / static_cast<float>(T) * w.ws[j];
    }
    return score;
}

void RerankPromptBuilder::run_ref_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) {
    const int32_t* tok = c.data(here());
    const int64_t* off = c.field_data<int64_t>(1, here());
    const int32_t* sel = ids.data(here());
    const size_t k = ids.numel();
    std::vector<std::pair<float, size_t>> scored(k);
    for (size_t i = 0; i < k; ++i) {
        const float score = ref_rerank_score(w_, q.data(here()), q.numel(), tok + off[sel[i]],
                                             static_cast<size_t>(off[sel[i] + 1] - off[sel[i]]), sep_);
        scored[i] = {score, i};
    }
    std::stable_sort(scored.begin(), scored.end(), [](auto& a, auto& b) { return a.first > b.first; });
    const size_t keep = std::min(keep_, k);
    size_t total = q.numel();
    for (size_t i = 0; i < keep; ++i) {
        const int32_t d = sel[scored[i].second];
        total += static_cast<size_t>(off[d + 1] - off[d]) + 1;
    }
    out.resize({total});
    int32_t* o = out.data(here());
    size_t pos = 0;
    for (size_t i = 0; i < keep; ++i) {
        const int32_t d = sel[scored[i].second];
        for (int64_t t = off[d]; t < off[d + 1]; ++t) {
            o[pos++] = tok[t];
        }
        o[pos++] = sep_;
    }
    for (size_t j = 0; j < q.numel(); ++j) {
        o[pos++] = q.data(here())[j];
    }
}

namespace {

/// BM25 index, scoring and top-k (any indexer), then `apply`.
template <typename Apply>
Pipeline make_rag(const runtime::Params& p, const BM25Config& c, std::shared_ptr<Apply> apply, const std::string& name) {
    auto prep = std::make_shared<BM25IndexBuilder>(c);
    auto score = std::make_shared<BM25Score>();
    auto topk = std::make_shared<DocTopK>(c.top_k);
    // indexer = "separate" | "fused" (scoring+top-k fused) | "fpga" (fused, U55C kernel of the variant)
    const std::string indexer = p.gets("indexer", "separate");
    if (indexer == "fpga") {
#ifdef HETEROLLM_WITH_TAPA
        return compose_pipe(prep, make_fpga_bm25(score, topk, c), apply);
#else
        throw NotImplementedError(name + ": indexer=fpga needs a build with TAPA=1");
#endif
    }
    if (indexer == "fused") return compose_pipe(prep, fuse(score, topk, "compute_rel+retrieval"), apply);
    if (indexer != "separate") throw FormatError(name + ": unknown indexer '" + indexer + "'");
    return compose_pipe(prep, score, topk, apply);
}

}  // namespace

void register_pipeline() {
    runtime::PipelineEntry e;
    e.name = "bm25_rag";
    e.description = "BM25 RAG: precomputed TF-IDF forward index (variant=manual: the manual FPGA kernel's "
                    "semantics), scoring, top-k documents, prompt building";
    e.env_keys = {"num_docs"};
    e.make = [](const runtime::Params& p) {
        const BM25Config c = BM25Config::from(p);
        return make_rag(p, c, std::make_shared<PromptBuilder>(c.sep), "bm25_rag");
    };
    e.example_inputs = [](Pipeline& p, const runtime::Env& env, uint64_t seed, const runtime::Params& params) {
        const size_t N = static_cast<size_t>(env_get(env, "num_docs", 1000));
        const int32_t V = static_cast<int32_t>(params.geti("vocab", 30000));
        const size_t avg = static_cast<size_t>(params.geti("doc_len", 64));
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<size_t> len(avg / 2, avg + avg / 2);
        // Zipf-like token frequencies so that BM25 idf varies across terms.
        std::uniform_real_distribution<double> u(0.0, 1.0);
        auto draw = [&]() { return static_cast<int32_t>(std::pow(static_cast<double>(V), u(rng))) % V + 1; };
        std::vector<int32_t> toks;
        std::vector<int64_t> off{0};
        for (size_t d = 0; d < N; ++d) {
            size_t n = len(rng);
            for (size_t t = 0; t < n; ++t) toks.push_back(draw());
            off.push_back(static_cast<int64_t>(toks.size()));
        }
        auto& c = p.get<Corpus>();
        c.assign(toks, {toks.size()});
        c.assign_field<int64_t>(1, off, {off.size()});
        std::vector<int32_t> q(static_cast<size_t>(params.geti("query_len", 8)));
        for (auto& t : q) t = draw();
        p.get<QueryTokens>().assign(q, {q.size()});
    };
    e.detect_env = [](Pipeline& p) { return runtime::Env{{"num_docs", static_cast<int64_t>(p.get<Corpus>().num_docs())}}; };
    runtime::PipelineEntry r = e;  // 2-stage RAG: the same lexical retrieval, then a cross-encoder reranker
    r.name = "bm25_rerank";
    r.description = "2-stage RAG: BM25 top-k candidates (as bm25_rag), cross-encoder reranking of the "
                    "candidates and prompt building from the best rerank_keep";
    r.make = [](const runtime::Params& p) {
        runtime::Params q = p;
        if (!q.num.count("top_k")) q.num["top_k"] = 32;  // candidates for the reranker
        const BM25Config c = BM25Config::from(q);
        auto apply = std::make_shared<RerankPromptBuilder>(RerankWeights::from(q),
                                                           static_cast<size_t>(q.geti("rerank_keep", 4)), c.sep);
        return make_rag(q, c, apply, "bm25_rerank");
    };
    runtime::Registry::get().add(std::move(e));
    runtime::Registry::get().add(std::move(r));
}

}  // namespace rag
}  // namespace lib
}  // namespace heterollm
