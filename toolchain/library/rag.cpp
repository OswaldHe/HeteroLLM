/**
 * @file rag.cpp
 * @brief BM25-RAG functional definition and registration.
 */
#include "rag.h"

#include <cmath>
#include <map>
#include <unordered_map>

namespace heterollm {
namespace lib {
namespace rag {

void BM25IndexBuilder::run_ref_kernel(const Corpus& c, BM25Index& idx) {
    const size_t N = c.num_docs();
    const int32_t* tok = c.data(here());
    const int64_t* off = c.field_data<int64_t>(1, here());
    std::vector<std::map<int32_t, int32_t>> tf(N);
    std::unordered_map<int32_t, int32_t> df;
    size_t nnz = 0;
    for (size_t d = 0; d < N; ++d) {
        for (int64_t t = off[d]; t < off[d + 1]; ++t) tf[d][tok[t]]++;
        for (auto& kv : tf[d]) df[kv.first]++;
        nnz += tf[d].size();
    }
    const float avgdl = N ? static_cast<float>(off[N]) / static_cast<float>(N) : 1.0f;
    idx.resize({nnz});
    idx.resize_field<int32_t>(1, {nnz});
    idx.resize_field<int64_t>(2, {N + 1});
    float* partial = idx.data(here());
    int32_t* terms = idx.field_data<int32_t>(1, here());
    int64_t* ptr = idx.field_data<int64_t>(2, here());
    size_t pos = 0;
    ptr[0] = 0;
    for (size_t d = 0; d < N; ++d) {
        const float dl = static_cast<float>(off[d + 1] - off[d]);
        const float norm = k1_ * (1.0f - b_ + b_ * dl / avgdl);
        for (auto& kv : tf[d]) {
            const float n_t = static_cast<float>(df[kv.first]);
            const float idf = std::log(1.0f + (static_cast<float>(N) - n_t + 0.5f) / (n_t + 0.5f));
            const float f = static_cast<float>(kv.second);
            terms[pos] = kv.first;
            partial[pos] = idf * f * (k1_ + 1.0f) / (f + norm);
            pos++;
        }
        ptr[d + 1] = static_cast<int64_t>(pos);
    }
}

void BM25Score::run_ref_kernel(const BM25Index& idx, const QueryTokens& q, DocScore& s) {
    const size_t N = idx.field(2).numel() - 1;
    const size_t Q = q.numel();
    s.resize({N});
    const float* partial = idx.data(here());
    const int32_t* terms = idx.field_data<int32_t>(1, here());
    const int64_t* ptr = idx.field_data<int64_t>(2, here());
    const int32_t* qt = q.data(here());
    float* out = s.data(here());
    for (size_t d = 0; d < N; ++d) {
        float acc = 0.0f;
        for (int64_t e = ptr[d]; e < ptr[d + 1]; ++e) {
            for (size_t j = 0; j < Q; ++j) {
                if (terms[e] == qt[j]) {
                    acc += partial[e];
                }
            }
        }
        out[d] = acc;
    }
}

void PromptBuilder::run_ref_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) {
    const int32_t* tok = c.data(here());
    const int64_t* off = c.field_data<int64_t>(1, here());
    const int32_t* sel = ids.data(here());
    size_t total = q.numel();
    for (size_t i = 0; i < ids.numel(); ++i) total += static_cast<size_t>(off[sel[i] + 1] - off[sel[i]]) + 1;
    out.resize({total});
    int32_t* o = out.data(here());
    size_t pos = 0;
    for (size_t i = 0; i < ids.numel(); ++i) {
        for (int64_t t = off[sel[i]]; t < off[sel[i] + 1]; ++t) o[pos++] = tok[t];
        o[pos++] = sep_;
    }
    for (size_t j = 0; j < q.numel(); ++j) o[pos++] = q.data(here())[j];
    HL_PERF_READ_BYTES(c, (total - q.numel()) * sizeof(int32_t));
}

void register_pipeline() {
    runtime::PipelineEntry e;
    e.name = "bm25_rag";
    e.description = "BM25 RAG: precomputed TF-IDF forward index, BM25 scoring, top-k documents, prompt building";
    e.env_keys = {"num_docs"};
    e.make = [](const runtime::Params& p) {
        return compose_pipe(std::make_shared<BM25IndexBuilder>(static_cast<float>(p.get("k1", 1.5)),
                                                               static_cast<float>(p.get("b", 0.75))),
                            std::make_shared<BM25Score>(),
                            std::make_shared<TopKRetrieval<DocScore, DocIds>>(static_cast<size_t>(p.geti("top_k", 5))),
                            std::make_shared<PromptBuilder>(static_cast<int32_t>(p.geti("sep_token", 0))));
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
    runtime::Registry::get().add(std::move(e));
}

}  // namespace rag
}  // namespace lib
}  // namespace heterollm
