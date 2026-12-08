/**
 * @file recurrent.cpp
 * @brief HMT/Titans and Engram functional definitions and registration.
 */
#include "recurrent.h"

#include <cmath>

namespace heterollm {
namespace lib {

namespace hmt {

void KeyProjection::run_ref_kernel(const MemoryBank& m, MemoryKeys& k) {
    const size_t N = m.dim(0);
    const size_t D = m.dim(1);
    k.resize({N, dk_});
    const float* x = m.data(here());
    float* out = k.data(here());
    HL_PERF_OFFCHIP_BYTES("weights", float, w_.size() * sizeof(float));
    for (size_t n = 0; n < N; ++n) {
        for (size_t j = 0; j < dk_; ++j) {
            float acc = 0.0f;
            for (size_t d = 0; d < D; ++d) {
                acc += x[n * D + d] * w_[d * dk_ + j];
            }
            out[n * dk_ + j] = acc;
        }
    }
}

void CrossAttention::run_ref_kernel(const MemoryKeys& k, const SegmentQuery& q, MemoryAttention& s) {
    const size_t N = k.dim(0);
    const size_t Dk = k.dim(1);
    s.resize({N});
    const float* kv = k.data(here());
    const float* qv = q.data(here());
    float* out = s.data(here());
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    for (size_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (size_t d = 0; d < Dk; ++d) {
            acc += qv[d] * kv[n * Dk + d];
        }
        out[n] = acc * scale;
    }
    ref_softmax(out, N);
}

void SoftRecall::run_ref_kernel(const MemoryAttention& s, const MemoryBank& m, RecalledMemory& r) {
    const size_t N = m.dim(0);
    const size_t D = m.dim(1);
    r.resize({D});
    const float* p = s.data(here());
    const float* x = m.data(here());
    float* out = r.data(here());
    for (size_t d = 0; d < D; ++d) {
        out[d] = 0.0f;
    }
    for (size_t n = 0; n < N; ++n) {
        for (size_t d = 0; d < D; ++d) {
            out[d] += p[n] * x[n * D + d];
        }
    }
}

void PrependMemory::run_ref_kernel(const RecalledMemory& r, const SegmentQuery& q, AugmentedSegment& out) {
    const size_t S = q.field(1).shape.at(0);
    const size_t D = q.field(1).shape.at(1);
    out.resize({S + 1, D});
    const float* seg = q.field_data<float>(1, here());
    std::copy(r.data(here()), r.data(here()) + D, out.data(here()));
    std::copy(seg, seg + S * D, out.data(here()) + D);
}

void register_pipeline() {
    runtime::PipelineEntry e;
    e.name = "hmt";
    e.description = "HMT/Titans memory-as-context: memory key projection, cross attention, soft recall, prepend";
    e.env_keys = {"num_memories"};
    e.make = [](const runtime::Params& p) {
        size_t D = static_cast<size_t>(p.geti("d_model", 256));
        size_t dk = static_cast<size_t>(p.geti("d_key", 64));
        auto w = p.array_or_random("w_key", {D, dk}, static_cast<uint64_t>(p.geti("seed", 0)) + 11,
                                   1.0f / std::sqrt(static_cast<float>(D)));
        return compose_pipe(std::make_shared<KeyProjection>(dk, std::move(w)), std::make_shared<CrossAttention>(),
                            std::make_shared<SoftRecall>(), std::make_shared<PrependMemory>());
    };
    e.example_inputs = [](Pipeline& p, const runtime::Env& env, uint64_t seed, const runtime::Params& params) {
        size_t N = static_cast<size_t>(env_get(env, "num_memories", 256));
        size_t D = static_cast<size_t>(params.geti("d_model", 256));
        size_t dk = static_cast<size_t>(params.geti("d_key", 64));
        size_t S = static_cast<size_t>(params.geti("segment_len", 32));
        p.get<MemoryBank>().assign(random_floats(N * D, seed), {N, D});
        auto& q = p.get<SegmentQuery>();
        q.assign(random_floats(dk, seed + 1), {dk});
        q.assign_field<float>(1, random_floats(S * D, seed + 2), {S, D});
    };
    e.detect_env = [](Pipeline& p) { return runtime::Env{{"num_memories", static_cast<int64_t>(p.get<MemoryBank>().dim(0))}}; };
    runtime::Registry::get().add(std::move(e));
}

}  // namespace hmt

namespace engram {

uint64_t ngram_hash(const int32_t* tokens, size_t pos, size_t order, uint64_t head) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (head * 0xBF58476D1CE4E5B9ull);
    for (size_t i = 0; i < order; ++i) {
        uint64_t t = pos >= i ? static_cast<uint64_t>(static_cast<uint32_t>(tokens[pos - i])) : 0ull;
        h = (h ^ t) * 0x100000001B3ull;
        h ^= h >> 29;
    }
    return h;
}

void LayoutBuilder::run_ref_kernel(const EngramTable& t, TableLayout& l) {
    const size_t H = t.field(1).numel();
    const int64_t* rows = t.field_data<int64_t>(1, here());
    l.resize({H, 2});
    int64_t* out = l.data(here());
    int64_t offset = 0;
    for (size_t h = 0; h < H; ++h) {
        out[h * 2] = offset;
        out[h * 2 + 1] = rows[h];
        offset += rows[h];
    }
}

void NgramHash::run_ref_kernel(const TableLayout& l, const TokenWindow& w, NgramRows& rows) {
    const size_t H = l.dim(0);
    const size_t S = w.numel();
    rows.resize({S, H});
    const int64_t* lay = l.data(here());
    const int32_t* tok = w.data(here());
    int64_t* out = rows.data(here());
    for (size_t s = 0; s < S; ++s) {
        for (size_t h = 0; h < H; ++h) {
            uint64_t key = ngram_hash(tok, s, 2 + h % 2, h);
            uint64_t bucket = key % static_cast<uint64_t>(lay[h * 2 + 1]);
            out[s * H + h] = lay[h * 2] + static_cast<int64_t>(bucket);
        }
    }
    // The hash mixes 2-3 tokens with xor/multiply/shift per head (see ngram_hash).
    HL_PERF_OPS(MUL, uint64_t, S * H * 3);
    HL_PERF_OPS(OTHER, uint64_t, S * H * 7);
}

void Gather::run_ref_kernel(const NgramRows& rows, const EngramTable& t, EngramEmbedding& e) {
    const size_t S = rows.dim(0);
    const size_t H = rows.dim(1);
    const size_t D = t.dim(1);
    e.resize({S, D});
    const int64_t* r = rows.data(here());
    const float* tab = t.data(here());
    float* out = e.data(here());
    for (size_t s = 0; s < S; ++s) {
        for (size_t d = 0; d < D; ++d) {
            out[s * D + d] = 0.0f;
        }
        for (size_t h = 0; h < H; ++h) {
            for (size_t d = 0; d < D; ++d) {
                out[s * D + d] += tab[r[s * H + h] * D + d];
            }
        }
    }
    HL_PERF_READ_BYTES(t, S * H * D * sizeof(float));
}

void Gate::run_ref_kernel(const EngramEmbedding& e, const TokenWindow& w, GatedHidden& out) {
    const size_t S = e.dim(0);
    const size_t D = e.dim(1);
    out.resize({S, D});
    const float* emb = e.data(here());
    const float* hid = w.field_data<float>(1, here());
    float* o = out.data(here());
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (size_t s = 0; s < S; ++s) {
        float dot = 0.0f;
        for (size_t d = 0; d < D; ++d) {
            dot += hid[s * D + d] * emb[s * D + d];
        }
        float g = 1.0f / (1.0f + std::exp(-dot * scale));
        for (size_t d = 0; d < D; ++d) {
            o[s * D + d] = hid[s * D + d] + g * emb[s * D + d];
        }
    }
}

void register_pipeline() {
    runtime::PipelineEntry e;
    e.name = "engram";
    e.description = "Engram n-gram memory: table layout, 64-bit n-gram hashing, gather, gated residual";
    e.env_keys = {"tokens"};
    e.make = [](const runtime::Params&) {
        return compose_pipe(std::make_shared<LayoutBuilder>(), std::make_shared<NgramHash>(), std::make_shared<Gather>(),
                            std::make_shared<Gate>());
    };
    e.example_inputs = [](Pipeline& p, const runtime::Env& env, uint64_t seed, const runtime::Params& params) {
        size_t S = static_cast<size_t>(env_get(env, "tokens", 64));
        size_t D = static_cast<size_t>(params.geti("d_model", 256));
        size_t H = static_cast<size_t>(params.geti("hash_heads", 4));
        std::vector<int64_t> head_rows(H);
        size_t T = 0;
        for (size_t h = 0; h < H; ++h) {
            head_rows[h] = static_cast<int64_t>(params.geti("rows_per_head", 4093)) + static_cast<int64_t>(2 * h);
            T += static_cast<size_t>(head_rows[h]);
        }
        auto& t = p.get<EngramTable>();
        t.assign(random_floats(T * D, seed), {T, D});
        t.assign_field<int64_t>(1, head_rows, {H});
        std::mt19937_64 rng(seed + 1);
        std::uniform_int_distribution<int32_t> tok(0, 100000);
        std::vector<int32_t> toks(S);
        for (auto& x : toks) x = tok(rng);
        auto& w = p.get<TokenWindow>();
        w.assign(toks, {S});
        w.assign_field<float>(1, random_floats(S * D, seed + 2), {S, D});
    };
    e.detect_env = [](Pipeline& p) { return runtime::Env{{"tokens", static_cast<int64_t>(p.get<TokenWindow>().numel())}}; };
    runtime::Registry::get().add(std::move(e));
}

}  // namespace engram
}  // namespace lib
}  // namespace heterollm
