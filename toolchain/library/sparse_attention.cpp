/**
 * @file sparse_attention.cpp
 * @brief LServe and SeerAttention-R functional definitions and registration.
 */
#include "sparse_attention.h"

#include <climits>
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
    int16_t* out = idx.data(here());
    std::vector<float> lo(D), hi(D);
    for (size_t p = 0; p < P; ++p) {
        for (size_t d = 0; d < D; ++d) {
            lo[d] = k[(p * page_) * D + d];
            hi[d] = k[(p * page_) * D + d];
        }
        for (size_t r = p * page_ + 1; r < std::min(L, (p + 1) * page_); ++r) {
            for (size_t d = 0; d < D; ++d) {
                lo[d] = std::min(lo[d], k[r * D + d]);
                hi[d] = std::max(hi[d], k[r * D + d]);
            }
        }
        for (size_t d = 0; d < D; ++d) {
            out[(p * 2) * D + d] = quantize_int16(lo[d] * scale_);
            out[(p * 2 + 1) * D + d] = quantize_int16(hi[d] * scale_);
        }
    }
}

void MinMaxScore::run_ref_kernel(const PageMinMax& idx, const AttnQuery& q, PageScore& s) {
    const size_t P = idx.dim(0);
    const size_t D = idx.dim(2);
    s.resize({P});
    const int16_t* mm = idx.data(here());
    const int16_t* qv = q.field_data<int16_t>(1, here());
    float* out = s.data(here());
    if (int8_) {
        const int sq = int8_shift(qv, D);
        std::vector<int8_t> q8(D), m8(2 * D);
        int8_quantize(qv, D, sq, q8.data());
        for (size_t p = 0; p < P; ++p) {
            const int sp = int8_shift(mm + p * 2 * D, 2 * D);
            int8_quantize(mm + p * 2 * D, 2 * D, sp, m8.data());
            int32_t bound = 0;
            for (size_t d = 0; d < D; ++d) bound += std::max(q8[d] * m8[d], q8[d] * m8[D + d]);
            out[p] = std::ldexp(static_cast<float>(bound), sp - sq);
        }
        return;
    }
    for (size_t p = 0; p < P; ++p) {
        int64_t bound = 0;
        for (size_t d = 0; d < D; ++d) {
            int32_t a = qv[d] * mm[(p * 2) * D + d];
            int32_t b = qv[d] * mm[(p * 2 + 1) * D + d];
            bound += std::max(a, b);
        }
        out[p] = static_cast<float>(bound);
    }
}

void KeyQuantizer::run_ref_kernel(const KVCache& kv, PageKeys& k) {
    const size_t n = kv.length() * kv.head_dim();
    k.resize({kv.length(), kv.head_dim()});
    const float* x = kv.data(here());
    int16_t* out = k.data(here());
    for (size_t i = 0; i < n; ++i) {
        out[i] = quantize_int16(x[i] * scale_);
    }
}

void PageMaxDot::run_ref_kernel(const PageKeys& k, const AttnQuery& q, PageScore& s) {
    const size_t L = k.dim(0);
    const size_t D = k.dim(1);
    const size_t P = (L + kPage - 1) / kPage;
    s.resize({P});
    const int16_t* kk = k.data(here());
    const int16_t* qv = q.field_data<int16_t>(1, here());
    float* out = s.data(here());
    for (size_t p = 0; p < P; ++p) {
        int64_t best = INT64_MIN;
        for (size_t t = p * kPage; t < std::min(L, (p + 1) * kPage); ++t) {
            int64_t dot = 0;
            for (size_t d = 0; d < D; ++d) {
                dot += qv[d] * kk[t * D + d];
            }
            best = std::max(best, dot);
        }
        out[p] = static_cast<float>(best);
    }
}

void register_pipeline() {
    runtime::PipelineEntry e;
    e.name = "lserve";
    e.description = "LServe: int16 page min/max index, page upper-bound scoring, top-k pages, block-sparse attention";
    e.env_keys = {"seq_len"};
    e.make = [](const runtime::Params& p) {
        size_t page = static_cast<size_t>(p.geti("page_size", 16));
        size_t k = static_cast<size_t>(p.geti("top_k", 64));
        const float scale = static_cast<float>(p.get("index_scale", 64.0));
        auto topk = std::make_shared<PageTopK>(k);
        // indexer = "separate" | "fused" | "fpga" (U55C kernel of the variant)
        const std::string indexer = p.gets("indexer", "separate");
        // variant = "bound" (LServe page bound, HeteroLLM) | "maxdot" (manual-deployment kernel semantics)
        if (p.gets("variant", "bound") == "maxdot") {
            auto quant = std::make_shared<KeyQuantizer>(scale);
            auto maxdot = std::make_shared<PageMaxDot>();
            auto attend = std::make_shared<BlockSparseAttention>(PageMaxDot::kPage);
            if (indexer == "fpga") {
#ifdef HETEROLLM_WITH_TAPA
                return compose_pipe(quant, make_fpga_lserve_maxdot(maxdot, topk, k), attend);
#else
                throw NotImplementedError("lserve: indexer=fpga needs a build with TAPA=1");
#endif
            }
            if (indexer == "fused") return compose_pipe(quant, fuse(maxdot, topk, "compute_rel+retrieval"), attend);
            return compose_pipe(quant, maxdot, topk, attend);
        }
        auto prep = std::make_shared<PageIndexBuilder>(page, scale);
        // precision = "int16" | "int8" (int8 page bound; the U55C kernel keeps the pages on chip)
        const std::string precision = p.gets("precision", "int16");
        if (precision != "int16" && precision != "int8") throw FormatError("lserve: precision must be 'int16' or 'int8'");
        auto score = std::make_shared<MinMaxScore>(precision == "int8");
        auto apply = std::make_shared<BlockSparseAttention>(page);
        if (indexer == "fpga") {
#ifdef HETEROLLM_WITH_TAPA
            return compose_pipe(prep, make_fpga_lserve(score, topk, k), apply);
#else
            throw NotImplementedError("lserve: indexer=fpga needs a build with TAPA=1");
#endif
        }
        if (indexer == "fused") return compose_pipe(prep, fuse(score, topk, "compute_rel+retrieval"), apply);
        if (indexer != "separate") throw FormatError("lserve: unknown indexer '" + indexer + "'");
        return compose_pipe(prep, score, topk, apply);
    };
    e.example_inputs = [](Pipeline& p, const runtime::Env& env, uint64_t seed, const runtime::Params& params) {
        fill_kv_and_query(p, static_cast<size_t>(env_get(env, "seq_len", 4096)),
                          static_cast<size_t>(params.geti("head_dim", 128)), seed,
                          static_cast<float>(params.get("index_scale", 64.0)));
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

void GateKeyQuantizer::run_ref_kernel(const KVCache& kv, GateKeys16& g) {
    const size_t L = kv.length();
    const size_t D = kv.head_dim();
    const size_t N = (L + block_ - 1) / block_;
    g.resize({N, d_gate_});
    const float* k = kv.data(here());
    int16_t* out = g.data(here());
    std::vector<float> pooled(D);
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
            out[n * d_gate_ + j] = quantize_int16(acc * scale_);
        }
    }
}

void GateIntScore::run_ref_kernel(const GateKeys16& g, const SeerQuery& q, BlockScore& s) {
    const size_t N = g.dim(0);
    const size_t Dg = g.dim(1);
    s.resize({N});
    const int16_t* k = g.data(here());
    const int16_t* qg = q.field_data<int16_t>(2, here());
    float* out = s.data(here());
    for (size_t n = 0; n < N; ++n) {
        int64_t dot = 0;
        for (size_t d = 0; d < Dg; ++d) {
            dot += qg[d] * k[n * Dg + d];
        }
        out[n] = static_cast<float>(dot);
    }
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
        auto app = std::make_shared<BlockAttention>(block);
        const std::string indexer = p.gets("indexer", "separate");
        // variant = "softmax" (SeerAttention-R, HeteroLLM) | "int" (manual-deployment kernel semantics)
        if (p.gets("variant", "softmax") == "int") {
            auto quant = std::make_shared<GateKeyQuantizer>(block, dg, std::move(w),
                                                            static_cast<float>(p.get("index_scale", 64.0)));
            auto score = std::make_shared<GateIntScore>();
            if (threshold) {
                const int t = static_cast<int>(p.geti("int_threshold", 0));
                auto sel = std::make_shared<IntThreshold>(static_cast<float>(t) + 1.0f);  // integer score > t
                if (indexer == "fpga") {
#ifdef HETEROLLM_WITH_TAPA
                    if (p.gets("fpga_kernel", "hl") == "manual")
                        return compose_pipe(quant, make_fpga_seer_threshold(score, sel, t), app);
                    return compose_pipe(quant, make_fpga_seer_threshold_hl(score, sel, t), app);
#else
                    throw NotImplementedError("seer: indexer=fpga needs a build with TAPA=1");
#endif
                }
                if (indexer == "fused") return compose_pipe(quant, fuse(score, sel, "compute_rel+retrieval"), app);
                return compose_pipe(quant, score, sel, app);
            }
            const size_t k = static_cast<size_t>(p.geti("top_k", 32));
            auto sel = std::make_shared<IntTopK>(k);
            if (indexer == "fpga") {
#ifdef HETEROLLM_WITH_TAPA
                if (p.gets("fpga_kernel", "hl") == "manual") return compose_pipe(quant, make_fpga_seer_topk(score, sel, k), app);
                return compose_pipe(quant, make_fpga_seer_topk_hl(score, sel, k), app);
#else
                throw NotImplementedError("seer: indexer=fpga needs a build with TAPA=1");
#endif
            }
            if (indexer == "fused") return compose_pipe(quant, fuse(score, sel, "compute_rel+retrieval"), app);
            return compose_pipe(quant, score, sel, app);
        }
        auto prep = std::make_shared<GateKeyBuilder>(block, dg, std::move(w));
        auto rel = std::make_shared<GateScore>();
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
        auto qg = random_floats(dg, seed + 3);
        std::vector<int16_t> qgi(dg);
        for (size_t d = 0; d < dg; ++d) qgi[d] = quantize_int16(qg[d] * static_cast<float>(params.get("index_scale", 64.0)));
        q.assign_field<float>(1, qg, {dg});
        q.assign_field<int16_t>(2, qgi, {dg});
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
