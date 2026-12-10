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
        auto proj = std::make_shared<KeyProjection>(dk, std::move(w));
        auto attn = std::make_shared<CrossAttention>();
        auto recall = std::make_shared<SoftRecall>();
        auto prepend = std::make_shared<PrependMemory>();
        // indexer = "separate" | "fused" (cross attention + recall) | "fpga" (fused, U55C kernel)
        const std::string indexer = p.gets("indexer", "separate");
        if (indexer == "fpga") {
#ifdef HETEROLLM_WITH_TAPA
            return compose_pipe(proj, make_fpga_hmt(attn, recall), prepend);
#else
            throw NotImplementedError("hmt: indexer=fpga needs a build with TAPA=1");
#endif
        }
        if (indexer == "fused") return compose_pipe(proj, fuse(attn, recall, "compute_rel+retrieval"), prepend);
        if (indexer != "separate") throw FormatError("hmt: unknown indexer '" + indexer + "'");
        return compose_pipe(proj, attn, recall, prepend);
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

void MultXorHash::run_ref_kernel(const TableLayout& l, const TokenWindow& w, NgramRows& rows) {
    const size_t H = l.dim(0);
    const size_t S = w.numel();
    rows.resize({S, H});
    const int64_t* lay = l.data(here());
    const int32_t* tok = w.data(here());
    int64_t* out = rows.data(here());
    constexpr uint64_t kMask = (1ull << 40) - 1;
    uint64_t s0 = static_cast<uint64_t>(pad_), s1 = s0, s2 = s0;
    for (size_t t = 0; t < S; ++t) {
        s2 = s1;
        s1 = s0;
        s0 = static_cast<uint64_t>(static_cast<int64_t>(tok[t]));
        const uint64_t mix2 = ((s0 * m_[0]) ^ (s1 * m_[1])) & kMask;
        const uint64_t mix3 = (mix2 ^ (s2 * m_[2])) & kMask;
        for (size_t h = 0; h < H; ++h) {
            const uint64_t mix = h < H / 2 ? mix2 : mix3;
            out[t * H + h] = lay[h * 2] + static_cast<int64_t>(mix % static_cast<uint64_t>(lay[h * 2 + 1]));
        }
    }
    HL_PERF_OPS(MUL, uint64_t, S * 3);
    HL_PERF_OPS(OTHER, uint64_t, S * (H * 2 + 4));
}

void GatherProject::run_ref_kernel(const NgramRows& rows, const EngramTable16& t, EngramKV& kv) {
    const size_t S = rows.dim(0);
    const size_t H = rows.dim(1);
    const size_t E = t.dim(1);
    const size_t C = H * E;
    if (w_.size() != rows_ * C) throw TypeError("engram: projection weights do not match heads x embed_dim");
    kv.resize({S, rows_});
    const int64_t* r = rows.data(here());
    const int16_t* tab = t.data(here());
    float* out = kv.data(here());
    std::vector<int32_t> x(C);
    for (size_t s = 0; s < S; ++s) {
        for (size_t h = 0; h < H; ++h) {
            for (size_t e = 0; e < E; ++e) {
                x[h * E + e] = tab[r[s * H + h] * E + e];
            }
        }
        for (size_t o = 0; o < rows_; ++o) {
            int64_t acc = 0;
            const int16_t* wr = w_.data() + o * C;
            for (size_t c = 0; c < C; ++c) {
                acc += static_cast<int64_t>(wr[c] * x[c]);
            }
            out[s * rows_ + o] = static_cast<float>(acc);
        }
    }
    HL_PERF_READ_BYTES(t, S * C * sizeof(int16_t));
    HL_PERF_OFFCHIP_BYTES("weights", int16_t, w_.size() * sizeof(int16_t));
}

namespace {
float ref_rms_inv(const float* x, size_t n) {
    float sq = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sq += x[i] * x[i];
    }
    return 1.0f / std::sqrt(sq / static_cast<float>(n) + 1e-5f);
}
}  // namespace

void GateConv::run_ref_kernel(const EngramKV& kv, const TokenWindow& w, GatedHidden& out) {
    const size_t G = w_.groups, D = w_.hidden, K = w_.conv_k, dil = w_.dilation;
    const size_t S = kv.dim(0);
    if (kv.dim(1) != (G + 1) * D) throw TypeError("engram: EngramKV must hold G keys and one value of the hidden size");
    out.resize({S, G * D});
    const float* x = kv.data(here());
    const float* hid = w.field_data<float>(1, here());
    float* o = out.data(here());
    std::vector<float> u(S * G * D), uinv(S * G), nk(D), nq(D);
    for (size_t t = 0; t < S; ++t) {
        const float* val = x + t * (G + 1) * D + G * D;
        for (size_t g = 0; g < G; ++g) {
            const float* k = x + t * (G + 1) * D + g * D;
            const float* h = hid + (t * G + g) * D;
            const float ik = ref_rms_inv(k, D), ih = ref_rms_inv(h, D);
            double dot = 0.0;
            for (size_t d = 0; d < D; ++d) {
                nk[d] = k[d] * ik * w_.norm1[g * D + d];
                nq[d] = h[d] * ih * w_.norm2[g * D + d];
                dot += static_cast<double>(nk[d]) * nq[d];
            }
            float score = static_cast<float>(dot / std::sqrt(static_cast<double>(D)));
            const float sign = score >= 0.0f ? 1.0f : -1.0f;
            score = std::sqrt(std::max(std::fabs(score), 1e-6f)) * sign;
            const float gate = 1.0f / (1.0f + std::exp(-score));
            float* ug = u.data() + (t * G + g) * D;
            for (size_t d = 0; d < D; ++d) {
                ug[d] = gate * val[d];
            }
            uinv[t * G + g] = ref_rms_inv(ug, D);
        }
    }
    for (size_t t = 0; t < S; ++t) {
        for (size_t g = 0; g < G; ++g) {
            for (size_t d = 0; d < D; ++d) {
                const size_t ch = g * D + d;
                float acc = 0.0f;
                for (size_t j = 0; j < K && j * dil <= t; ++j) {
                    const size_t src = t - j * dil;
                    acc += w_.conv[ch * K + j] * (u[(src * G + g) * D + d] * uinv[src * G + g] * w_.conv_norm[ch]);
                }
                const float silu = acc / (1.0f + std::exp(-acc));
                const size_t i = (t * G + g) * D + d;
                o[i] = u[i] + silu + hid[i];
            }
        }
    }
}

namespace {

constexpr int64_t kKernelModuli[2][8] = {{646403, 646411, 646421, 646423, 646433, 646453, 646519, 646523},
                                         {646537, 646543, 646549, 646571, 646573, 646577, 646609, 646619}};

/// Rows of every head: rows_per_head = 0 selects the moduli of the U55C kernel (8 heads per n-gram).
std::vector<int64_t> deepseek_head_rows(const runtime::Params& p) {
    const size_t hn = static_cast<size_t>(p.geti("heads_per_ngram", 8));
    const int64_t base = p.geti("rows_per_head", 0);
    if (base == 0 && hn != 8) throw TypeError("engram: rows_per_head = 0 (kernel tables) needs heads_per_ngram = 8");
    std::vector<int64_t> rows(2 * hn);
    for (size_t h = 0; h < 2 * hn; ++h) rows[h] = base == 0 ? kKernelModuli[h / 8][h % 8] : base + static_cast<int64_t>(2 * h);
    return rows;
}

std::vector<int16_t> random_int16(size_t n, uint64_t seed, int range) {
    std::vector<int16_t> v(n);
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    for (auto& e : v) {  // splitmix64: fast enough for the 1.3 GB kernel tables
        x += 0x9E3779B97F4A7C15ull;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        e = static_cast<int16_t>(static_cast<int>(z % static_cast<uint64_t>(2 * range + 1)) - range);
    }
    return v;
}

Pipeline make_deepseek(const runtime::Params& p) {
    const size_t hn = static_cast<size_t>(p.geti("heads_per_ngram", 8));
    const size_t E = static_cast<size_t>(p.geti("embed_dim", 64));
    const size_t G = static_cast<size_t>(p.geti("groups", 4));
    const size_t D = static_cast<size_t>(p.geti("d_model", 1024));
    const uint64_t seed = static_cast<uint64_t>(p.geti("seed", 0));
    const size_t R = (G + 1) * D, C = 2 * hn * E;
    std::vector<int16_t> w;
    auto it = p.arrays.find("w_kv");
    if (it != p.arrays.end()) {
        if (it->second.second != std::vector<size_t>{R, C}) throw TypeError("parameter 'w_kv' has the wrong shape");
        for (float v : it->second.first) w.push_back(quantize_int16(v));
    } else {
        w = random_int16(R * C, seed + 21, 64);
    }
    auto near_one = [&](const std::string& k, std::vector<size_t> shape, uint64_t sd) {
        const bool given = p.arrays.count(k) > 0;
        auto v = p.array_or_random(k, shape, seed + sd, 0.1f);
        if (!given)
            for (auto& x : v) x += 1.0f;
        return v;
    };
    GateConv::Weights gw;
    gw.groups = G;
    gw.hidden = D;
    gw.conv_k = static_cast<size_t>(p.geti("conv_kernel", 4));
    gw.dilation = static_cast<size_t>(p.geti("conv_dilation", 3));
    gw.norm1 = near_one("norm1", {G, D}, 22);
    gw.norm2 = near_one("norm2", {G, D}, 23);
    gw.conv = p.array_or_random("conv", {G * D, gw.conv_k}, seed + 24, 0.1f);
    gw.conv_norm = near_one("conv_norm", {G, D}, 25);
    auto hash = std::make_shared<MultXorHash>(p.geti("pad_id", 2), p.geti("mult_0", 123457), p.geti("mult_1", 654323),
                                              p.geti("mult_2", 314159));
    auto proj = std::make_shared<GatherProject>(R, std::move(w));
    auto apply = std::make_shared<GateConv>(std::move(gw));
    if (p.gets("indexer", "separate") == "fpga") {
#ifdef HETEROLLM_WITH_TAPA
        return compose_pipe(std::make_shared<LayoutBuilder16>(), make_fpga_engram(hash, proj), apply);
#else
        throw NotImplementedError("engram: indexer=fpga needs a build with TAPA=1");
#endif
    }
    if (p.gets("indexer", "separate") == "fused")  // hashing + gather/projection fused, as on the U55C
        return compose_pipe(std::make_shared<LayoutBuilder16>(), fuse(hash, proj, "compute_rel+retrieval"), apply);
    return compose_pipe(std::make_shared<LayoutBuilder16>(), hash, proj, apply);
}

void deepseek_inputs(Pipeline& p, size_t S, uint64_t seed, const runtime::Params& params) {
    const size_t E = static_cast<size_t>(params.geti("embed_dim", 64));
    const size_t G = static_cast<size_t>(params.geti("groups", 4));
    const size_t D = static_cast<size_t>(params.geti("d_model", 1024));
    auto rows = deepseek_head_rows(params);
    size_t T = 0;
    for (auto r : rows) T += static_cast<size_t>(r);
    auto& t = p.get<EngramTable16>();
    t.assign(random_int16(T * E, seed, 64), {T, E});
    t.assign_field<int64_t>(1, rows, {rows.size()});
    std::mt19937_64 rng(seed + 1);
    std::uniform_int_distribution<int32_t> tok(0, 129279);  // DeepSeek-V3 vocabulary
    std::vector<int32_t> toks(S);
    for (auto& x : toks) x = tok(rng);
    auto& w = p.get<TokenWindow>();
    w.assign(toks, {S});
    w.assign_field<float>(1, random_floats(S * G * D, seed + 2), {S, G * D});
}

}  // namespace

void register_pipeline() {
    runtime::PipelineEntry e;
    e.name = "engram";
    e.description =
        "Engram n-gram memory. variant=generic: table layout, 64-bit n-gram hashing, gather, gated residual; "
        "variant=deepseek: multiplicative-xor hashing, int16 gather + KV projection, RMSNorm gate + short conv";
    e.env_keys = {"tokens"};
    e.make = [](const runtime::Params& p) {
        // variant = "generic" | "deepseek" (the GPU-FPGA deployment of kernels/deepseek_engram)
        if (p.gets("variant", "generic") == "deepseek") return make_deepseek(p);
        return compose_pipe(std::make_shared<LayoutBuilder>(), std::make_shared<NgramHash>(), std::make_shared<Gather>(),
                            std::make_shared<Gate>());
    };
    e.example_inputs = [](Pipeline& p, const runtime::Env& env, uint64_t seed, const runtime::Params& params) {
        size_t S = static_cast<size_t>(env_get(env, "tokens", 64));
        if (params.gets("variant", "generic") == "deepseek") {
            deepseek_inputs(p, S, seed, params);
            return;
        }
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
