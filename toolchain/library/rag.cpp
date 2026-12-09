/**
 * @file rag.cpp
 * @brief BM25-RAG functional definition and registration.
 */
#include "rag.h"

#include <algorithm>
#include <cmath>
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
        for (int64_t t = off[d]; t < off[d + 1]; ++t) tf[d][tok[t]]++;
        for (auto& kv : tf[d]) df[kv.first]++;
    }
    const bool manual = cfg_.manual();
    auto kept = [&](size_t d, int32_t t) { return !manual || (t >= 0 && t < 65536 && t % 16 == int32_t(d % 16)); };
    size_t nnz = 0;
    for (size_t d = 0; d < N; ++d)
        for (auto& kv : tf[d]) nnz += kept(d, kv.first);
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
        for (auto& kv : df)
            if (kv.first >= 0 && kv.first < 65536) dft[kv.first] = kv.second;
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
    e.description = "BM25 RAG: precomputed TF-IDF forward index (variant=manual: the manual FPGA kernel's "
                    "semantics), scoring, top-k documents, prompt building";
    e.env_keys = {"num_docs"};
    e.make = [](const runtime::Params& p) {
        const BM25Config c = BM25Config::from(p);
        auto prep = std::make_shared<BM25IndexBuilder>(c);
        auto score = std::make_shared<BM25Score>();
        auto topk = std::make_shared<DocTopK>(c.top_k);
        auto apply = std::make_shared<PromptBuilder>(c.sep);
        // indexer = "separate" | "fused" (scoring+top-k fused) | "fpga" (fused, U55C kernel of the variant)
        const std::string indexer = p.gets("indexer", "separate");
        if (indexer == "fpga") {
#ifdef HETEROLLM_WITH_TAPA
            return compose_pipe(prep, make_fpga_bm25(score, topk, c), apply);
#else
            throw NotImplementedError("bm25_rag: indexer=fpga needs a build with TAPA=1");
#endif
        }
        if (indexer == "fused") return compose_pipe(prep, fuse(score, topk, "compute_rel+retrieval"), apply);
        if (indexer != "separate") throw FormatError("bm25_rag: unknown indexer '" + indexer + "'");
        return compose_pipe(prep, score, topk, apply);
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
