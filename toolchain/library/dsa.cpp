/**
 * @file dsa.cpp
 * @brief Functional definition and registration of the DSA pipeline.
 */
#include "dsa.h"

#include <cmath>

namespace heterollm {
namespace lib {
namespace dsa {

Config Config::from(const runtime::Params& p) {
    Config c;
    c.d_latent = static_cast<size_t>(p.geti("d_latent", static_cast<int64_t>(c.d_latent)));
    c.d_index = static_cast<size_t>(p.geti("d_index", static_cast<int64_t>(c.d_index)));
    c.index_heads = static_cast<size_t>(p.geti("index_heads", static_cast<int64_t>(c.index_heads)));
    c.heads = static_cast<size_t>(p.geti("heads", static_cast<int64_t>(c.heads)));
    c.top_k = static_cast<size_t>(p.geti("top_k", static_cast<int64_t>(c.top_k)));
    c.index_scale = static_cast<float>(p.get("index_scale", c.index_scale));
    c.precision = p.gets("precision", c.precision);
    if (c.precision != "int16" && c.precision != "int8") throw FormatError("dsa: precision must be 'int16' or 'int8'");
    c.seed = static_cast<uint64_t>(p.geti("seed", 0));
    return c;
}

void IndexKeyProjection::run_ref_kernel(const LatentKV& kv, KeyIndex& idx) {
    const size_t B = kv.dim(0);
    const size_t L = kv.dim(1);
    const size_t Dl = cfg_.d_latent;
    const size_t Di = cfg_.d_index;
    idx.resize({B, L, Di});
    const float* x = kv.data(here());
    int16_t* k = idx.data(here());
    std::vector<float> row(Di);
    HL_PERF_OFFCHIP_BYTES("weights", float, w_.size() * sizeof(float));
    for (size_t b = 0; b < B; ++b) {
        for (size_t l = 0; l < L; ++l) {
            for (size_t j = 0; j < Di; ++j) {
                float acc = 0.0f;
                for (size_t c = 0; c < Dl; ++c) {
                    acc += x[(b * L + l) * Dl + c] * w_[c * Di + j];
                }
                row[j] = acc;
            }
            for (size_t j = 0; j < Di / 2; ++j) {
                float theta = static_cast<float>(l) * std::pow(10000.0f, -2.0f * j / Di);
                float cs = std::cos(theta);
                float sn = std::sin(theta);
                float a = row[2 * j] * cs - row[2 * j + 1] * sn;
                float e = row[2 * j] * sn + row[2 * j + 1] * cs;
                row[2 * j] = a;
                row[2 * j + 1] = e;
            }
            for (size_t j = 0; j < Di; ++j) {
                float qv = std::round(row[j] * cfg_.index_scale);
                k[(b * L + l) * Di + j] = static_cast<int16_t>(std::min(32767.0f, std::max(-32768.0f, qv)));
            }
        }
    }
}

void LightningIndexer::run_ref_kernel(const KeyIndex& idx, const Query& q, IndexScore& s) {
    const size_t B = idx.dim(0);
    const size_t L = idx.dim(1);
    const size_t Di = idx.dim(2);
    const size_t H = cfg_.index_heads;
    s.resize({B, L});
    const int16_t* k = idx.data(here());
    const int16_t* qi = q.data(here());
    const float* w = q.field_data<float>(1, here());
    float* out = s.data(here());
    if (cfg_.int8()) {  // power-of-two int8 scaling per vector, exact fixed-point head sum
        std::vector<int8_t> q8(H * Di), k8(Di);
        std::vector<int> sq(H);
        std::vector<int32_t> W(H);
        for (size_t b = 0; b < B; ++b) {
            for (size_t h = 0; h < H; ++h) {
                sq[h] = int8_shift(qi + (b * H + h) * Di, Di);
                int8_quantize(qi + (b * H + h) * Di, Di, sq[h], q8.data() + h * Di);
            }
            const int F = int8_weights(w + b * H, sq.data(), H, W.data());
            for (size_t l = 0; l < L; ++l) {
                const int16_t* kl = k + (b * L + l) * Di;
                const int st = int8_shift(kl, Di);
                int8_quantize(kl, Di, st, k8.data());
                int64_t acc = 0;
                for (size_t h = 0; h < H; ++h) {
                    int64_t dot = 0;
                    for (size_t c = 0; c < Di; ++c) dot += q8[h * Di + c] * k8[c];
                    acc += static_cast<int64_t>(W[h]) * std::max<int64_t>(dot, 0);
                }
                out[b * L + l] = std::ldexp(static_cast<float>(acc), st - F);
            }
        }
        return;
    }
    for (size_t b = 0; b < B; ++b) {
        for (size_t l = 0; l < L; ++l) {
            float total = 0.0f;
            for (size_t h = 0; h < H; ++h) {
                int64_t dot = 0;
                for (size_t c = 0; c < Di; ++c) {
                    dot += qi[(b * H + h) * Di + c] * k[(b * L + l) * Di + c];
                }
                total += w[b * H + h] * static_cast<float>(std::max<int64_t>(dot, 0));
            }
            out[b * L + l] = total;
        }
    }
}

void SparseLatentAttention::run_ref_kernel(const LatentKV& kv, const TopKIds& ids, const Query& q, AttnOut& out) {
    const size_t B = kv.dim(0);
    const size_t L = kv.dim(1);
    const size_t Dl = kv.dim(2);
    const size_t H = cfg_.heads;
    const size_t K = ids.dim(1);
    out.resize({B, H, Dl});
    const float* x = kv.data(here());
    const float* qa = q.field_data<float>(2, here());
    const int32_t* sel = ids.data(here());
    float* o = out.data(here());
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            ref_attend_rows(qa + (b * H + h) * Dl, x + b * L * Dl, x + b * L * Dl, Dl, sel + b * K, K,
                            o + (b * H + h) * Dl);
        }
    }
    HL_PERF_READ_BYTES(kv, B * K * Dl * sizeof(float));
}

Pipeline make(const runtime::Params& p) {
    Config c = Config::from(p);
    if (c.d_index % 2) throw FormatError("dsa: d_index must be even");
    auto w = p.array_or_random("w_index", {c.d_latent, c.d_index}, c.seed + 101, 1.0f / std::sqrt(float(c.d_latent)));
    auto prep = std::make_shared<IndexKeyProjection>(c, std::move(w));
    auto rel = std::make_shared<LightningIndexer>(c);
    auto topk = std::make_shared<TopK>(c.top_k);
    auto apply = std::make_shared<SparseLatentAttention>(c);
    // indexer = "separate" (4 stages) | "fused" (ComputeRel+Retrieval fused) | "fpga" (fused, U55C kernel)
    const std::string indexer = p.gets("indexer", "separate");
    if (indexer == "fpga") {
#ifdef HETEROLLM_WITH_TAPA
        return compose_pipe(prep, make_fpga_indexer(rel, topk, c), apply);
#else
        throw NotImplementedError("dsa: indexer=fpga needs a build with TAPA=1");
#endif
    }
    if (indexer == "fused") return compose_pipe(prep, fuse(rel, topk, "compute_rel+retrieval"), apply);
    if (indexer != "separate") throw FormatError("dsa: unknown indexer '" + indexer + "'");
    return compose_pipe(prep, rel, topk, apply);
}

void register_pipeline() {
    runtime::PipelineEntry e;
    e.name = "dsa";
    e.description = "DeepSeek sparse attention: lightning indexer + top-k + sparse latent attention";
    e.env_keys = {"seq_len", "batch"};
    e.make = make;
    e.example_inputs = [](Pipeline& p, const runtime::Env& env, uint64_t seed, const runtime::Params& params) {
        Config c = Config::from(params);
        size_t L = static_cast<size_t>(env_get(env, "seq_len", 4096));
        size_t B = static_cast<size_t>(env_get(env, "batch", 1));
        p.get<LatentKV>().assign(random_floats(B * L * c.d_latent, seed), {B, L, c.d_latent});
        auto& q = p.get<Query>();
        auto qf = random_floats(B * c.index_heads * c.d_index, seed + 1);
        std::vector<int16_t> qi(qf.size());
        for (size_t i = 0; i < qf.size(); ++i) qi[i] = static_cast<int16_t>(std::lround(qf[i] * c.index_scale));
        q.assign(qi, {B, c.index_heads, c.d_index});
        q.assign_field<float>(1, random_floats(B * c.index_heads, seed + 2, 0.f, 1.f), {B, c.index_heads});
        q.assign_field<float>(2, random_floats(B * c.heads * c.d_latent, seed + 3), {B, c.heads, c.d_latent});
    };
    e.detect_env = [](Pipeline& p) {
        auto& kv = p.get<LatentKV>();
        return runtime::Env{{"seq_len", static_cast<int64_t>(kv.dim(1))}, {"batch", static_cast<int64_t>(kv.dim(0))}};
    };
    runtime::Registry::get().add(std::move(e));
}

}  // namespace dsa
}  // namespace lib
}  // namespace heterollm
