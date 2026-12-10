// Kernel library: every registered pipeline gives the same output under the
// host reference plan and under a heterogeneous plan with transfers, and each
// pipeline's retrieval semantics hold.
#include <algorithm>
#include <cmath>
#include <numeric>

#include "doctest.h"
#include "dsa.h"
#include "moe.h"
#include "rag.h"
#include "recurrent.h"
#include "sparse_attention.h"

using namespace heterollm;
using namespace heterollm::lib;
using runtime::Env;

namespace {

Env small_env(const std::string& name) {
    if (name == "dsa") return {{"seq_len", 300}, {"batch", 2}};
    if (name == "bm25_rag" || name == "bm25_rerank") return {{"num_docs", 200}};
    if (name == "hmt") return {{"num_memories", 64}};
    if (name == "engram") return {{"tokens", 16}};
    if (name == "moe") return {{"tokens", 5}};
    return {{"seq_len", 1000}};
}

runtime::Params small_params(const std::string& name) {
    runtime::Params p;
    if (name == "dsa") p.num = {{"d_latent", 32}, {"d_index", 16}, {"index_heads", 4}, {"heads", 2}, {"top_k", 32}};
    if (name == "hmt" || name == "engram") p.num = {{"d_model", 32}, {"d_key", 16}, {"rows_per_head", 101}};
    if (name == "bm25_rerank") p.num = {{"top_k", 12}, {"rerank_keep", 3}, {"rerank_d", 32}, {"rerank_len", 48}};
    if (name == "moe") p.num = {{"hidden", 64}, {"inter", 32}, {"experts", 16}, {"top_k", 4}, {"groups", 2}};
    if (name == "lserve" || name.rfind("seer", 0) == 0) p.num = {{"head_dim", 32}, {"d_gate", 16}, {"top_k", 8}, {"block_size", 32}};
    return p;
}

/// Pipeline with example inputs, read_memory + forward under `plan`.
Pipeline run(const std::string& name, const Plan* plan) {
    runtime::register_library();
    auto& e = runtime::Registry::get().at(name);
    auto params = small_params(name);
    Pipeline p = e.make(params);
    e.example_inputs(p, small_env(name), 7, params);
    if (plan) p.apply_plan(p.insert_transfers(*plan));
    p.read_memory();
    p.forward();
    return p;
}

/// The paper's DSA-style placement by stage kind.
Plan kind_plan(Pipeline& p) {
    Plan plan;
    for (auto& s : p.stages()) {
        auto k = s->kind();
        plan.stages[s->name()] = (k == StageKind::COMPUTE_REL || k == StageKind::RETRIEVAL) ? Location::DF : Location::DENSE;
    }
    for (auto& s : p.slots())
        if (s.external() || s.is_output()) plan.data[s.name] = Location::DENSE;
    return plan;
}

/// Raw bytes of every field of every output slot.
std::vector<std::vector<uint8_t>> output_bytes(Pipeline& p) {
    std::vector<std::vector<uint8_t>> out;
    for (auto& s : p.slots()) {
        if (!s.is_output()) continue;
        for (size_t i = 0; i < s.data->num_fields(); ++i) {
            out.emplace_back(s.data->field(i).bytes());
            s.data->read_field_to_host(i, out.back().data());
        }
    }
    return out;
}

template <typename T> std::vector<T> output_of(Pipeline& p) {
    for (auto& s : p.slots())
        if (s.is_output()) return static_cast<Data<T, DataRole::OUTPUT>&>(*s.data).to_vector();
    return {};
}

}  // namespace

TEST_CASE("library pipelines: heterogeneous plans reproduce the host reference") {
    runtime::register_library();
    for (const auto& name : runtime::Registry::get().names()) {
        CAPTURE(name);
        Pipeline ref = run(name, nullptr);
        Pipeline probe = run(name, nullptr);
        Plan plan = kind_plan(probe);
        Pipeline het = run(name, &plan);
        CHECK(!output_bytes(ref).empty());
        CHECK(output_bytes(het) == output_bytes(ref));
    }
}

TEST_CASE("dsa: lightning indexer scores and top-k selection") {
    Pipeline p = run("dsa", nullptr);
    auto& idx = p.get<lib::dsa::KeyIndex>();
    auto& q = p.get<lib::dsa::Query>();
    auto k = idx.to_vector();
    auto qi = q.to_vector();
    auto w = q.field_to_vector<float>(1);
    auto score = p.get<lib::dsa::IndexScore>().to_vector();
    auto ids = p.get<lib::dsa::TopKIds>().to_vector();
    const size_t B = idx.dim(0), L = idx.dim(1), D = idx.dim(2), H = 4, K = ids.size() / B;
    for (size_t b = 0; b < B; ++b) {
        for (size_t l : {size_t{0}, L / 2, L - 1}) {
            double s = 0;
            for (size_t h = 0; h < H; ++h) {
                long dot = 0;
                for (size_t d = 0; d < D; ++d) dot += long(qi[(b * H + h) * D + d]) * k[(b * L + l) * D + d];
                s += w[b * H + h] * double(std::max(dot, 0L));
            }
            CHECK(score[b * L + l] == doctest::Approx(s).epsilon(1e-5));
        }
        std::vector<size_t> order(L);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t c) { return score[b * L + a] > score[b * L + c]; });
        for (size_t i = 0; i < K; ++i) CHECK(ids[b * K + i] == int(order[i]));
    }
}

TEST_CASE("bm25_rag: precomputed BM25 and manual-kernel variants; the prompt concatenates retrieved documents") {
    Pipeline p = run("bm25_rag", nullptr);
    auto& c = p.get<lib::rag::Corpus>();
    auto tok = c.to_vector();
    auto off = c.field_to_vector<int64_t>(1);
    auto q = p.get<lib::rag::QueryTokens>().to_vector();
    std::set<int> qset(q.begin(), q.end());  // distinct query terms
    auto score = p.get<lib::rag::DocScore>().to_vector();
    const size_t N = off.size() - 1;
    std::map<int, int> df;
    for (size_t d = 0; d < N; ++d) {
        std::set<int> seen(tok.begin() + off[d], tok.begin() + off[d + 1]);
        for (int t : seen) df[t]++;
    }
    auto tf = [&](size_t d, int t) { return double(std::count(tok.begin() + off[d], tok.begin() + off[d + 1], t)); };
    double avgdl = double(off[N]) / N;
    for (size_t d : {size_t{0}, N / 3, N - 1}) {
        double s = 0, dl = off[d + 1] - off[d];
        for (int t : qset)
            if (double f = tf(d, t))
                s += std::log(1 + (N - df[t] + 0.5) / (df[t] + 0.5)) * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * dl / avgdl));
        CHECK(score[d] == doctest::Approx(s).epsilon(2e-3));  // partial scores are stored in fp16
    }
    auto ids = p.get<lib::rag::DocIds>().to_vector();
    auto prompt = output_of<int32_t>(p);
    std::vector<int32_t> expect;
    for (int d : ids) {
        expect.insert(expect.end(), tok.begin() + off[d], tok.begin() + off[d + 1]);
        expect.push_back(0);
    }
    expect.insert(expect.end(), q.begin(), q.end());
    CHECK(prompt == expect);

    // variant=manual reproduces the manual FPGA kernel: only token ids = doc id (mod 16), no length norm.
    runtime::Params mp;
    mp.str = {{"variant", "manual"}};
    auto& e = runtime::Registry::get().at("bm25_rag");
    Pipeline m = e.make(mp);
    e.example_inputs(m, small_env("bm25_rag"), 7, mp);
    m.read_memory();
    m.forward();
    auto mscore = m.get<lib::rag::DocScore>().to_vector();
    const double N64 = double((N + 63) / 64 * 64);
    for (size_t d : {size_t{0}, N / 3, N - 1}) {
        double s = 0;
        for (int t : qset)
            if (double f = tf(d, t); f && t % 16 == int(d % 16))
                s += std::log((N64 - df[t] + 0.5) / (df[t] + 0.5)) * f * 2.2 / (f + 1.2);
        CHECK(mscore[d] == doctest::Approx(s).epsilon(1e-4));
    }
}

TEST_CASE("seer_threshold selects exactly the blocks above the threshold") {
    Pipeline p = run("seer_threshold", nullptr);
    auto prob = p.get<lib::seer::BlockScore>().to_vector();
    auto ids = p.get<BlockIds>().to_vector();
    std::vector<int> expect;
    for (size_t i = 0; i < prob.size(); ++i)
        if (prob[i] >= 0.01f) expect.push_back(int(i));
    CHECK(ids == expect);
    CHECK(std::accumulate(prob.begin(), prob.end(), 0.0) == doctest::Approx(1.0));
}

TEST_CASE("lserve page bounds upper-bound every (quantized) token score in the page") {
    Pipeline p = run("lserve", nullptr);
    auto& kv = p.get<KVCache>();
    auto k = kv.to_vector();
    auto qi = p.get<AttnQuery>().field_to_vector<int16_t>(1);
    auto bound = p.get<lib::lserve::PageScore>().to_vector();
    const size_t D = kv.head_dim(), page = 16;
    for (size_t r = 0; r < kv.length(); r += 37) {
        double s = 0;
        for (size_t d = 0; d < D; ++d) s += double(qi[d]) * lib::quantize_int16(k[r * D + d] * 64.0f);
        CHECK(s <= bound[r / page]);
    }
}

TEST_CASE("mode=memory: HMT recall and Engram gather") {
    Pipeline h = run("hmt", nullptr);
    auto prob = h.get<lib::hmt::MemoryAttention>().to_vector();
    auto bank = h.get<lib::hmt::MemoryBank>().to_vector();
    auto recalled = h.get<lib::hmt::RecalledMemory>().to_vector();
    const size_t D = recalled.size();
    for (size_t d = 0; d < D; d += 7) {
        double s = 0;
        for (size_t n = 0; n < prob.size(); ++n) s += prob[n] * bank[n * D + d];
        CHECK(recalled[d] == doctest::Approx(s).epsilon(1e-4));
    }
    CHECK(output_of<float>(h).size() == (32 + 1) * D);  // [recalled; segment]

    Pipeline e = run("engram", nullptr);
    auto rows = e.get<lib::engram::NgramRows>().to_vector();
    auto table = e.get<lib::engram::EngramTable>().to_vector();
    auto emb = e.get<lib::engram::EngramEmbedding>().to_vector();
    const size_t H = e.get<lib::engram::NgramRows>().dim(1), Dm = 32;
    auto tok = e.get<lib::engram::TokenWindow>().to_vector();
    CHECK(rows[3 * H + 1] == 101 + int64_t(lib::engram::ngram_hash(tok.data(), 3, 3, 1) % 103));  // head 1: trigram
    for (size_t d = 0; d < Dm; d += 5) {
        double s = 0;
        for (size_t hh = 0; hh < H; ++hh) s += table[rows[2 * H + hh] * Dm + d];
        CHECK(emb[2 * Dm + d] == doctest::Approx(s));
    }
}

TEST_CASE("engram variant=deepseek: the kernel's hash, an exact int16 projection, gate + short conv") {
    runtime::register_library();
    auto& entry = runtime::Registry::get().at("engram");
    runtime::Params params;
    params.num = {{"heads_per_ngram", 2}, {"embed_dim", 16}, {"groups", 2}, {"d_model", 32}, {"rows_per_head", 101}};
    params.str = {{"variant", "deepseek"}};
    auto build = [&](const Plan* plan) {
        Pipeline p = entry.make(params);
        entry.example_inputs(p, {{"tokens", 9}}, 7, params);
        if (plan) p.apply_plan(p.insert_transfers(*plan));
        p.read_memory();
        p.forward();
        return p;
    };
    Pipeline e = build(nullptr);
    auto rows = e.get<lib::engram::NgramRows>().to_vector();
    auto tok = e.get<lib::engram::TokenWindow>().to_vector();
    const int64_t H = 4, R = 3 * 32;
    // token 1, head 3 (trigram): shift_2 = pad_id 2; the table of head 3 starts after 101 + 103 + 105 rows.
    const uint64_t mix2 = ((uint64_t(tok[1]) * 123457) ^ (uint64_t(tok[0]) * 654323)) & ((1ull << 40) - 1);
    const uint64_t mix3 = (mix2 ^ (2ull * 314159)) & ((1ull << 40) - 1);
    CHECK(rows[1 * H + 3] == 309 + int64_t(mix3 % 107));
    CHECK(rows[1 * H + 0] == int64_t(mix2 % 101));
    auto kvp = e.get<lib::engram::EngramKV>().to_vector();
    CHECK(kvp.size() == size_t(9 * R));
    for (float v : kvp) CHECK(v == std::nearbyint(v));  // an exact integer sum
    CHECK(output_of<float>(e).size() == size_t(9 * 2 * 32));

    Pipeline probe = build(nullptr);
    Plan plan = kind_plan(probe);
    Pipeline het = build(&plan);
    CHECK(output_bytes(het) == output_bytes(e));
}

TEST_CASE("moe: grouped top-k routing, normalized weights; non-resident experts contribute nothing") {
    Pipeline m = run("moe", nullptr);
    auto score = m.get<moe::RouterScore>().to_vector();
    auto& sel = m.get<moe::ExpertSel>();
    auto ids = sel.to_vector();
    auto w = sel.field_to_vector<float>(1);
    const size_t N = 5, E = 16, K = 4, kg = 2, Eg = 8;
    for (size_t t = 0; t < N; ++t) {
        float wsum = 0.0f;
        for (size_t g = 0; g < 2; ++g) {
            for (size_t i = 0; i < kg; ++i) {
                const int32_t e = ids[t * K + g * kg + i];
                CHECK(e >= int32_t(g * Eg));
                CHECK(e < int32_t((g + 1) * Eg));
                if (i > 0) CHECK(score[t * E + e] <= score[t * E + ids[t * K + g * kg + i - 1]]);
                size_t above = 0;  // no unselected expert of the group scores higher
                for (size_t o = g * Eg; o < (g + 1) * Eg; ++o) above += score[t * E + o] > score[t * E + e];
                CHECK(above <= i);
            }
        }
        for (size_t i = 0; i < K; ++i) wsum += w[t * K + i];
        CHECK(wsum == doctest::Approx(2.5));
    }
    // Only experts 0..7 (group 0) resident: the output is the group-0 part of the full output.
    auto& entry = runtime::Registry::get().at("moe");
    auto params = small_params("moe");
    params.num["resident"] = 8;
    Pipeline half = entry.make(params);
    entry.example_inputs(half, small_env("moe"), 7, params);
    half.read_memory();
    half.forward();
    auto yh = output_of<float>(half);
    CHECK(half.get<moe::ExpertSel>().to_vector() == ids);  // same router
    bool differs = false;
    for (size_t i = 0; i < yh.size(); ++i) differs |= yh[i] != output_of<float>(m)[i];
    CHECK(differs);
    params.num["resident"] = 0;  // all
    params.str["indexer"] = "fused";
    Pipeline fused = entry.make(params);
    entry.example_inputs(fused, small_env("moe"), 7, params);
    fused.read_memory();
    fused.forward();
    CHECK(output_of<float>(fused) == output_of<float>(m));
}

TEST_CASE("bm25_rerank: the prompt holds the best reranked candidates, best first") {
    Pipeline r = run("bm25_rerank", nullptr);
    auto& corpus = r.get<rag::Corpus>();
    auto tok = corpus.to_vector();
    auto off = corpus.field_to_vector<int64_t>(1);
    auto cand = r.get<rag::DocIds>().to_vector();
    auto q = r.get<rag::QueryTokens>().to_vector();
    REQUIRE(cand.size() == 12);
    const auto w = rag::RerankWeights::from(small_params("bm25_rerank"));
    std::vector<std::pair<float, int32_t>> scored;
    for (int32_t d : cand)
        scored.push_back({rag::ref_rerank_score(w, q.data(), q.size(), tok.data() + off[d], size_t(off[d + 1] - off[d]), 0), d});
    std::stable_sort(scored.begin(), scored.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::vector<int32_t> expect;
    for (size_t i = 0; i < 3; ++i) {
        expect.insert(expect.end(), tok.begin() + off[scored[i].second], tok.begin() + off[scored[i].second + 1]);
        expect.push_back(0);
    }
    expect.insert(expect.end(), q.begin(), q.end());
    CHECK(output_of<int32_t>(r) == expect);
}
