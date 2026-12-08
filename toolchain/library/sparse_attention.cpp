/**
 * @file sparse_attention.cpp
 * @brief LServe and SeerAttention-R functional definitions and registration.
 */
#include "sparse_attention.h"

#include <cmath>

namespace heterollm {
namespace lib {

namespace lserve {

void PageIndexBuilder::run_ref_kernel(const KVCache& kv, PageMinMax& idx) {
    const size_t L = kv.length();
    const size_t D = kv.head_dim();
    const size_t P = (L + page_ - 1) / page_;
    idx.resize({P, 2, D});
    const float* k = kv.data(here());
    float* out = idx.data(here());
    for (size_t p = 0; p < P; ++p) {
        for (size_t d = 0; d < D; ++d) {
            out[(p * 2) * D + d] = k[(p * page_) * D + d];
            out[(p * 2 + 1) * D + d] = k[(p * page_) * D + d];
        }
        for (size_t r = p * page_ + 1; r < std::min(L, (p + 1) * page_); ++r) {
            for (size_t d = 0; d < D; ++d) {
                out[(p * 2) * D + d] = std::min(out[(p * 2) * D + d], k[r * D + d]);
                out[(p * 2 + 1) * D + d] = std::max(out[(p * 2 + 1) * D + d], k[r * D + d]);
            }
        }
    }
}

void MinMaxScore::run_ref_kernel(const PageMinMax& idx, const AttnQuery& q, PageScore& s) {
    const size_t P = idx.dim(0);
    const size_t D = idx.dim(2);
    s.resize({P});
    const float* mm = idx.data(here());
    const float* qv = q.data(here());
    float* out = s.data(here());
    for (size_t p = 0; p < P; ++p) {
        float bound = 0.0f;
        for (size_t d = 0; d < D; ++d) {
            bound += std::max(qv[d] * mm[(p * 2) * D + d], qv[d] * mm[(p * 2 + 1) * D + d]);
        }
        out[p] = bound;
    }
}

void register_pipeline() {
    runtime::PipelineEntry e;
    e.name = "lserve";
    e.description = "LServe: page min/max index, max-reduction scoring, top-k pages, block-sparse attention";
    e.env_keys = {"seq_len"};
    e.make = [](const runtime::Params& p) {
        size_t page = static_cast<size_t>(p.geti("page_size", 16));
        size_t k = static_cast<size_t>(p.geti("top_k", 64));
        return compose_pipe(std::make_shared<PageIndexBuilder>(page), std::make_shared<MinMaxScore>(),
                            std::make_shared<TopKRetrieval<PageScore, BlockIds>>(k),
                            std::make_shared<BlockSparseAttention>(page));
    };
    e.example_inputs = [](Pipeline& p, const runtime::Env& env, uint64_t seed, const runtime::Params& params) {
        fill_kv_and_query(p, static_cast<size_t>(env_get(env, "seq_len", 4096)),
                          static_cast<size_t>(params.geti("head_dim", 128)), seed);
    };
    e.detect_env = [](Pipeline& p) { return runtime::Env{{"seq_len", static_cast<int64_t>(p.get<KVCache>().length())}}; };
    runtime::Registry::get().add(std::move(e));
}

}  // namespace lserve

namespace seer {

void GateKeyBuilder::run_ref_kernel(const KVCache& kv, GateKeys& g) {
    const size_t L = kv.length();
    const size_t D = kv.head_dim();
    const size_t N = (L + block_ - 1) / block_;
    g.resize({N, d_gate_});
    const float* k = kv.data(here());
    float* out = g.data(here());
    std::vector<float> pooled(D);
    HL_PERF_OFFCHIP_BYTES("weights", float, w_.size() * sizeof(float));
    for (size_t n = 0; n < N; ++n) {
        const size_t end = std::min(L, (n + 1) * block_);
        for (size_t d = 0; d < D; ++d) {
            pooled[d] = 0.0f;
        }
        for (size_t r = n * block_; r < end; ++r) {
            for (size_t d = 0; d < D; ++d) {
                pooled[d] += k[r * D + d];
            }
        }
        for (size_t d = 0; d < D; ++d) {
            pooled[d] /= static_cast<float>(end - n * block_);
        }
        for (size_t j = 0; j < d_gate_; ++j) {
            float acc = 0.0f;
            for (size_t d = 0; d < D; ++d) {
                acc += pooled[d] * w_[d * d_gate_ + j];
            }
            out[n * d_gate_ + j] = acc;
        }
    }
}

void GateScore::run_ref_kernel(const GateKeys& g, const SeerQuery& q, BlockScore& s) {
    const size_t N = g.dim(0);
    const size_t Dg = g.dim(1);
    s.resize({N});
    const float* k = g.data(here());
    const float* qg = q.field_data<float>(1, here());
    float* out = s.data(here());
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dg));
    for (size_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (size_t d = 0; d < Dg; ++d) {
            acc += qg[d] * k[n * Dg + d];
        }
        out[n] = acc * scale;
    }
    ref_softmax(out, N);
}

void BlockAttention::run_ref_kernel(const KVCache& kv, const BlockIds& ids, const SeerQuery& q, SeerOutput& out) {
    const size_t D = kv.head_dim();
    auto rows = block_rows(ids.data(here()), ids.numel(), block_, kv.length());
    out.resize({D});
    ref_attend_rows(q.data(here()), kv.data(here()), kv.field_data<float>(1, here()), D, rows.data(), rows.size(),
                    out.data(here()));
    HL_PERF_READ_BYTES(kv, 2 * rows.size() * D * sizeof(float));
}

namespace {
runtime::PipelineEntry make_entry(const std::string& name, bool threshold) {
    runtime::PipelineEntry e;
    e.name = name;
    e.description = std::string("SeerAttention-R: pooled+projected gate keys, gate scoring, ") +
                    (threshold ? "threshold" : "top-k") + " block selection, block-sparse attention";
    e.env_keys = {"seq_len"};
    e.make = [threshold](const runtime::Params& p) {
        size_t block = static_cast<size_t>(p.geti("block_size", 64));
        size_t D = static_cast<size_t>(p.geti("head_dim", 128));
        size_t dg = static_cast<size_t>(p.geti("d_gate", 64));
        auto w = p.array_or_random("w_gate", {D, dg}, static_cast<uint64_t>(p.geti("seed", 0)) + 7,
                                   1.0f / std::sqrt(static_cast<float>(D)));
        auto prep = std::make_shared<GateKeyBuilder>(block, dg, std::move(w));
        auto rel = std::make_shared<GateScore>();
        auto app = std::make_shared<BlockAttention>(block);
        if (threshold)
            return compose_pipe(prep, rel,
                                std::make_shared<ThresholdRetrieval<BlockScore, BlockIds>>(
                                    static_cast<float>(p.get("threshold", 0.01))),
                                app);
        return compose_pipe(prep, rel,
                            std::make_shared<TopKRetrieval<BlockScore, BlockIds>>(static_cast<size_t>(p.geti("top_k", 32))),
                            app);
    };
    e.example_inputs = [](Pipeline& p, const runtime::Env& env, uint64_t seed, const runtime::Params& params) {
        size_t L = static_cast<size_t>(env_get(env, "seq_len", 4096));
        size_t D = static_cast<size_t>(params.geti("head_dim", 128));
        size_t dg = static_cast<size_t>(params.geti("d_gate", 64));
        auto& kv = p.get<KVCache>();
        kv.assign(random_floats(L * D, seed), {L, D});
        kv.assign_field<float>(1, random_floats(L * D, seed + 1), {L, D});
        auto& q = p.get<SeerQuery>();
        q.assign(random_floats(D, seed + 2), {D});
        q.assign_field<float>(1, random_floats(dg, seed + 3), {dg});
    };
    e.detect_env = [](Pipeline& p) { return runtime::Env{{"seq_len", static_cast<int64_t>(p.get<KVCache>().length())}}; };
    return e;
}
}  // namespace

void register_pipelines() {
    runtime::Registry::get().add(make_entry("seer_topk", false));
    runtime::Registry::get().add(make_entry("seer_threshold", true));
}

}  // namespace seer
}  // namespace lib
}  // namespace heterollm
