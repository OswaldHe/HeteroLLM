/**
 * @file moe.cpp
 * @brief MoE functional definitions (the float operations, in order, of the
 *        U55C kernel's reference model) and registration.
 */
#include "moe.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <typeindex>

namespace heterollm {
namespace lib {
namespace moe {

namespace {
float ref_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float ref_global_scale(const float* v, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        mx = std::max(mx, std::fabs(v[i]));
    }
    return mx > 0.0f ? mx / 32767.0f : 1.0f;
}

/// Resident slot of every global expert id (-1 when not resident).
std::vector<int32_t> resident_slots(const ExpertBank& b, const int32_t* ids) {
    std::vector<int32_t> slot(b.experts(), -1);
    for (size_t r = 0; r < b.resident(); ++r) {
        slot.at(static_cast<size_t>(ids[r])) = static_cast<int32_t>(r);
    }
    return slot;
}
}  // namespace

int16_t quantize_global(float v, float inv_scale) {  // not counted: cast + clamp
    long q = std::lrintf(v * inv_scale);
    return static_cast<int16_t>(std::min(32767L, std::max(-32768L, q)));
}

void RouterQuantizer::run_ref_kernel(const ExpertBank& b, RouterTable& r) {
    const size_t E = b.experts(), H = b.hidden();
    const float* g = b.field_data<float>(4, here());
    const float scale = ref_global_scale(g, E * H), inv = 1.0f / scale;
    r.resize({E, H});
    int16_t* out = r.data(here());
    for (size_t i = 0; i < E * H; ++i) {
        out[i] = quantize_global(g[i], inv);
    }
    r.resize_field<float>(1, {E});
    std::copy(b.field_data<float>(5, here()), b.field_data<float>(5, here()) + E, r.field_data<float>(1, here()));
    r.resize_field<float>(2, {2});
    r.field_data<float>(2, here())[0] = scale;
    r.field_data<float>(2, here())[1] = 0.0f;
}

void RouterScoring::run_ref_kernel(const RouterTable& r, const TokenBatch& x, RouterScore& s) {
    const size_t E = r.dim(0), H = r.dim(1), N = x.tokens();
    const int16_t* g = r.data(here());
    const float* bias = r.field_data<float>(1, here());
    const float ws = r.field_data<float>(2, here())[0], wshift = r.field_data<float>(2, here())[1];
    const int16_t* xq = x.field_data<int16_t>(1, here());
    const float xs = x.field_data<float>(2, here())[0];
    s.resize({N, E});
    float* out = s.data(here());
    for (size_t t = 0; t < N; ++t) {
        for (size_t e = 0; e < E; ++e) {
            int64_t acc = 0;
            for (size_t d = 0; d < H; ++d) {
                acc += static_cast<int64_t>(xq[t * H + d]) * g[e * H + d];
            }
            out[t * E + e] = ref_sigmoid(static_cast<float>(acc) * xs * ws + wshift) + bias[e];
        }
    }
}

void GroupedTopK::run_ref_kernel(const RouterScore& s, ExpertSel& sel) {
    const size_t N = s.dim(0), E = s.dim(1), G = groups_, kg = k_ / groups_, Eg = E / G;
    if (E % G != 0 || kg > Eg) throw TypeError("moe: experts must split into groups of at least top_k / groups");
    sel.resize({N, k_});
    sel.resize_field<float>(1, {N, k_});
    const float* sc = s.data(here());
    int32_t* ids = sel.data(here());
    float* w = sel.field_data<float>(1, here());
    std::vector<int32_t> top_id(k_);
    std::vector<float> top_w(k_);
    for (size_t t = 0; t < N; ++t) {
        for (size_t g = 0; g < G; ++g) {
            int32_t* gi = top_id.data() + g * kg;
            float* gw = top_w.data() + g * kg;
            std::fill(gi, gi + kg, static_cast<int32_t>(g * Eg));
            std::fill(gw, gw + kg, -1e30f);
            for (size_t e = g * Eg; e < (g + 1) * Eg; ++e) {
                const float v = sc[t * E + e];
                for (size_t i = 0; i < kg; ++i) {
                    if (v > gw[i]) {
                        for (size_t j = kg - 1; j > i; --j) {
                            gi[j] = gi[j - 1];
                            gw[j] = gw[j - 1];
                        }
                        gi[i] = static_cast<int32_t>(e);
                        gw[i] = v;
                        break;
                    }
                }
            }
        }
        float wsum = 0.0f;
        for (size_t i = 0; i < kg; ++i) {
            for (size_t g = 0; g < G; ++g) {
                if (top_w[g * kg + i] > -1e29f) {
                    wsum += top_w[g * kg + i];
                }
            }
        }
        const float scale_w = wsum > 1e-12f ? route_scale_ / wsum : 0.0f;
        for (size_t i = 0; i < k_; ++i) {
            ids[t * k_ + i] = top_id[i];
            w[t * k_ + i] = top_w[i] * scale_w;
        }
    }
}

void ExpertFFN::run_ref_kernel(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) {
    const size_t H = b.hidden(), I = b.inter(), N = x.tokens(), K = sel.dim(1);
    const int16_t* w1 = b.data(here());
    const int16_t* w3 = b.field_data<int16_t>(1, here());
    const int16_t* w2 = b.field_data<int16_t>(2, here());
    const float* dq = b.field_data<float>(6, here());
    const auto slot = resident_slots(b, b.field_data<int32_t>(3, here()));
    const int16_t* xq = x.field_data<int16_t>(1, here());
    const float xs = x.field_data<float>(2, here())[0];
    const int32_t* ids = sel.data(here());
    const float* rw = sel.field_data<float>(1, here());
    y.resize({N, H});
    float* out = y.data(here());
    std::fill(out, out + N * H, 0.0f);
    std::vector<float> inter(I);
    std::vector<int16_t> iq(I);
    size_t used = 0;
    for (size_t t = 0; t < N; ++t) {
        const int16_t* xt = xq + t * H;
        for (size_t i = 0; i < K; ++i) {
            const int32_t rel = slot.at(static_cast<size_t>(ids[t * K + i]));
            if (rel < 0) continue;  // computed by the device that holds this expert
            ++used;
            const int16_t* a = w1 + static_cast<size_t>(rel) * I * H;
            const int16_t* c = w3 + static_cast<size_t>(rel) * I * H;
            for (size_t r = 0; r < I; ++r) {
                int64_t acc1 = 0, acc3 = 0;
                for (size_t d = 0; d < H; ++d) {
                    acc1 += static_cast<int64_t>(xt[d]) * a[r * H + d];
                    acc3 += static_cast<int64_t>(xt[d]) * c[r * H + d];
                }
                const float f1 = static_cast<float>(acc1) * dq[0] * xs + dq[1];
                const float f3 = static_cast<float>(acc3) * dq[2] * xs + dq[3];
                inter[r] = f1 * ref_sigmoid(f1) * f3;
            }
            const float is = ref_global_scale(inter.data(), I), inv = 1.0f / is;
            for (size_t r = 0; r < I; ++r) {
                iq[r] = quantize_global(inter[r], inv);
            }
            const int16_t* o = w2 + static_cast<size_t>(rel) * H * I;
            for (size_t r = 0; r < H; ++r) {
                int64_t acc2 = 0;
                for (size_t cI = 0; cI < I; ++cI) {
                    acc2 += static_cast<int64_t>(iq[cI]) * o[r * I + cI];
                }
                out[t * H + r] += rw[t * K + i] * (static_cast<float>(acc2) * dq[4] * is + dq[5]);
            }
        }
    }
    HL_PERF_READ_BYTES(b, used * 3 * I * H * sizeof(int16_t));
}

namespace {

std::vector<int16_t> random_int16(size_t n, uint64_t seed, int range) {
    std::vector<int16_t> v(n);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 3;
    for (auto& e : v) {  // splitmix64
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        e = static_cast<int16_t>(static_cast<int>(z % static_cast<uint64_t>(2 * range + 1)) - range);
    }
    return v;
}

struct Dims {
    size_t H, I, E, R, k, groups;
    explicit Dims(const runtime::Params& p)
        : H(static_cast<size_t>(p.geti("hidden", 7168))), I(static_cast<size_t>(p.geti("inter", 2048))),
          E(static_cast<size_t>(p.geti("experts", 256))), R(static_cast<size_t>(p.geti("resident", 0))),
          k(static_cast<size_t>(p.geti("top_k", 8))), groups(static_cast<size_t>(p.geti("groups", 2))) {
        if (R == 0 || R > E) R = E;
    }
};

/// Run stage s on the objects given, in the order of its inputs and outputs.
void run_stage(BaseStage& s, std::initializer_list<DataBase*> ins, std::initializer_list<DataBase*> outs) {
    auto pick = [](const std::vector<SlotSpec>& specs, std::initializer_list<DataBase*> objs) {
        std::vector<DataBase*> v;
        for (const auto& sp : specs)
            for (DataBase* d : objs)
                if (std::type_index(typeid(*d)) == sp.type) {
                    v.push_back(d);
                    break;
                }
        return v;
    };
    s.execute_erased(pick(s.input_specs(), ins), pick(s.output_specs(), outs));
}

/// HETEROLLM_STREAM_VERBOSE: per-call phase times of the token stream on stderr.
struct StreamPhases {
    explicit StreamPhases(const char* what) : what_(what), on_(std::getenv("HETEROLLM_STREAM_VERBOSE") != nullptr) {
        t_ = t0_ = std::chrono::steady_clock::now();
    }
    void mark(const char* phase) {
        if (!on_) return;
        const auto t = std::chrono::steady_clock::now();
        text_ += std::string(" ") + phase + " " + std::to_string(std::chrono::duration<double, std::micro>(t - t_).count());
        t_ = t;
    }
    ~StreamPhases() {
        if (on_)
            std::fprintf(stderr, "stream %s:%s total %.1f us\n", what_, text_.c_str(),
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0_).count());
    }
    const char* what_;
    bool on_;
    std::chrono::steady_clock::time_point t0_, t_;
    std::string text_;
};

}  // namespace

TokenStream::TokenStream(const TokenBatch& tokens, RouterTable& table, ExpertBank& bank, std::shared_ptr<BaseStage> router_df,
                         std::shared_ptr<BaseStage> router_dense, std::shared_ptr<BaseStage> ffn)
    : N_(tokens.tokens()), H_(tokens.dim(1)), x_(tokens.field_to_vector<int16_t>(1)),
      x_scale_(tokens.field_to_vector<float>(2).at(0)), table_(table), bank_(bank), router_df_(std::move(router_df)),
      router_dense_(std::move(router_dense)), ffn_(std::move(ffn)), back_ffn_(ffn_) {
    if (router_df_) router_df_->set_device(Location::DF);
    if (router_dense_) router_dense_->set_device(Location::DENSE);
    ffn_->set_device(Location::DENSE);
    resident_.assign(bank.experts(), 0);
    for (int32_t e : bank.field_to_vector<int32_t>(3)) resident_.at(static_cast<size_t>(e)) = 1;
}

void TokenStream::set_dense_ffn(std::shared_ptr<BaseStage> ffn) {
    ffn_ = std::move(ffn);
    ffn_->set_device(Location::DENSE);
}

void TokenStream::set_back_ffn(std::shared_ptr<BaseStage> ffn) {
    back_ffn_ = std::move(ffn);
    back_ffn_->set_device(Location::DENSE);
}

std::shared_ptr<TokenBatch> TokenStream::rows_(const std::vector<size_t>& q, Location l) {
    std::shared_ptr<TokenBatch> x;
    {
        std::lock_guard<std::mutex> g(mu_);
        auto& free = pool_[{static_cast<int>(l), q.size()}];
        if (!free.empty()) {
            x = std::move(free.back());
            free.pop_back();
        }
    }
    if (!x) {
        x = std::make_shared<TokenBatch>();
        x->assign(std::vector<float>{}, {q.size(), 0}, l);  // the float hidden states: read by neither the router nor the FFNs
        x->assign_field<int16_t>(1, std::vector<int16_t>(q.size() * H_), {q.size(), H_}, l);
        x->assign_field<float>(2, std::vector<float>{x_scale_}, {1}, l);
    }
    // contiguous runs of rows straight from the host copy into the reused buffer
    std::vector<int16_t> xi(q.size() * H_);
    for (size_t i = 0; i < q.size(); ++i) std::copy_n(x_.begin() + static_cast<long>(q[i] * H_), H_, xi.begin() + static_cast<long>(i * H_));
    x->set_field_from_host(1, xi.data(), dtype_of<int16_t>(), {q.size(), H_}, l);
    return x;
}

void TokenStream::release_(std::shared_ptr<TokenBatch> x, Location l) {
    std::lock_guard<std::mutex> g(mu_);
    pool_[{static_cast<int>(l), x->tokens()}].push_back(std::move(x));
}

void TokenStream::front_df_(const std::vector<size_t>& q) {
    StreamPhases ph("front_df");
    auto x = rows_(q, Location::DF);
    auto sel = std::make_shared<ExpertSel>();
    ph.mark("rows");
    run_stage(*router_df_, {&table_, x.get()}, {sel.get()});
    ph.mark("router");
    release_(std::move(x), Location::DF);
    const size_t k = sel->dim(1);
    std::vector<int32_t> ids(q.size() * k);
    std::vector<float> w(q.size() * k);
    sel->read_field_to_host(0, ids.data());
    sel->read_field_to_host(1, w.data());
    std::lock_guard<std::mutex> g(mu_);
    if (k_ != k) {
        k_ = k;
        ids_.assign(N_ * k, -1);
        w_.assign(N_ * k, 0.0f);
    }
    for (size_t i = 0; i < q.size(); ++i) {
        std::copy_n(ids.begin() + static_cast<long>(i * k), k, ids_.begin() + static_cast<long>(q[i] * k));
        std::copy_n(w.begin() + static_cast<long>(i * k), k, w_.begin() + static_cast<long>(q[i] * k));
    }
}

std::vector<int> TokenStream::keys_(size_t q) const {
    std::vector<int> ks;
    for (size_t j = 0; j < k_; ++j) {
        const int32_t e = ids_[q * k_ + j];
        if (e >= 0 && resident_.at(static_cast<size_t>(e))) ks.push_back(e);
    }
    return ks;
}

void TokenStream::back_(const std::vector<size_t>& q) {
    StreamPhases ph("back");
    std::vector<int32_t> ids(q.size() * k_);
    std::vector<float> w(q.size() * k_);
    {
        std::lock_guard<std::mutex> g(mu_);
        for (size_t i = 0; i < q.size(); ++i) {
            std::copy_n(ids_.begin() + static_cast<long>(q[i] * k_), k_, ids.begin() + static_cast<long>(i * k_));
            std::copy_n(w_.begin() + static_cast<long>(q[i] * k_), k_, w.begin() + static_cast<long>(i * k_));
        }
    }
    ph.mark("gather");
    auto x = rows_(q, Location::DENSE);
    ph.mark("rows");
    auto sel = std::make_shared<ExpertSel>();
    sel->assign(ids, {q.size(), k_}, Location::DENSE);
    sel->assign_field<float>(1, w, {q.size(), k_}, Location::DENSE);
    ph.mark("sel");
    auto out = std::make_shared<MoEOutput>();
    run_stage(*back_ffn_, {&bank_, sel.get(), x.get()}, {out.get()});
    ph.mark("ffn");
    {
        std::lock_guard<std::mutex> g(mu_);
        done_.push_back({q, sel, out});
    }
    release_(std::move(x), Location::DENSE);
    ph.mark("free");
}

void TokenStream::dense_(const std::vector<size_t>& q) {
    auto x = rows_(q, Location::DENSE);
    auto sel = std::make_shared<ExpertSel>();
    run_stage(*router_dense_, {&table_, x.get()}, {sel.get()});
    auto out = std::make_shared<MoEOutput>();
    run_stage(*ffn_, {&bank_, sel.get(), x.get()}, {out.get()});
    release_(std::move(x), Location::DENSE);
    std::lock_guard<std::mutex> g(mu_);
    done_.push_back({q, sel, out});
}

runtime::StreamOps TokenStream::ops() {
    runtime::StreamOps o;
    if (router_df_) o.front_df = [this](const std::vector<size_t>& q) { front_df_(q); };
    o.back = [this](const std::vector<size_t>& q) { back_(q); };
    if (router_dense_) o.dense = [this](const std::vector<size_t>& q) { dense_(q); };
    o.keys = [this](size_t q) { return keys_(q); };
    return o;
}

void TokenStream::clear() {
    std::lock_guard<std::mutex> g(mu_);
    std::fill(ids_.begin(), ids_.end(), -1);
    std::fill(w_.begin(), w_.end(), 0.0f);
    done_.clear();
}

std::vector<float> TokenStream::outputs() const {
    std::vector<float> y(N_ * H_, 0.0f);
    for (const Done& d : done_) {
        std::vector<float> rows(d.q.size() * H_);
        d.out->read_field_to_host(0, rows.data());
        for (size_t i = 0; i < d.q.size(); ++i)
            std::copy_n(rows.begin() + static_cast<long>(i * H_), H_, y.begin() + static_cast<long>(d.q[i] * H_));
    }
    return y;
}

std::vector<int32_t> TokenStream::expert_ids() const {
    size_t k = done_.empty() ? 0 : done_.front().sel->dim(1);
    std::vector<int32_t> ids(N_ * k, -1);
    for (const Done& d : done_) {
        std::vector<int32_t> rows(d.q.size() * k);
        d.sel->read_field_to_host(0, rows.data());
        for (size_t i = 0; i < d.q.size(); ++i)
            std::copy_n(rows.begin() + static_cast<long>(i * k), k, ids.begin() + static_cast<long>(d.q[i] * k));
    }
    return ids;
}

std::vector<float> TokenStream::expert_weights() const {
    size_t k = done_.empty() ? 0 : done_.front().sel->dim(1);
    std::vector<float> w(N_ * k, 0.0f);
    for (const Done& d : done_) {
        std::vector<float> rows(d.q.size() * k);
        d.sel->read_field_to_host(1, rows.data());
        for (size_t i = 0; i < d.q.size(); ++i)
            std::copy_n(rows.begin() + static_cast<long>(i * k), k, w.begin() + static_cast<long>(d.q[i] * k));
    }
    return w;
}

void register_pipeline() {
    runtime::PipelineEntry e;
    e.name = "moe";
    e.description = "MoE as an MPP: int16 router table, sigmoid router scores, grouped top-k experts, "
                    "int16 expert FFNs of the resident experts (kernels/moe semantics)";
    e.env_keys = {"tokens"};
    e.make = [](const runtime::Params& p) {
        const Dims d(p);
        auto quant = std::make_shared<RouterQuantizer>();
        auto score = std::make_shared<RouterScoring>();
        auto topk = std::make_shared<GroupedTopK>(d.k, d.groups, static_cast<float>(p.get("route_scale", 2.5)));
        // ffn = "pairs" (weights read per (token, expert) pair) | "grouped" (per expert and call)
        // | "split" (grouped, with the experts the U55C finishes sooner on it: FpgaGroupedFFN)
        const std::string fm = p.gets("ffn", "pairs");
        if (fm != "pairs" && fm != "grouped" && fm != "split") throw FormatError("moe: unknown ffn '" + fm + "'");
        auto ffn = std::make_shared<ExpertFFN>(fm != "pairs");
        if (fm == "split") {
#if defined(HETEROLLM_WITH_TAPA) && defined(HETEROLLM_WITH_HIP)
            ffn->set_fpga(std::make_shared<FpgaGroupedFFN>());
#else
            throw NotImplementedError("moe: ffn=split needs a build with HIP=1 TAPA=1");
#endif
        }
        // indexer = "separate" | "fused" (router + top-k) | "fpga_router" (router + top-k on the
        // U55C, FFNs on the GPU) | "fpga" (router + top-k + FFNs on the U55C)
        const std::string indexer = p.gets("indexer", "separate");
        if (indexer == "fpga" || indexer == "fpga_router") {
#ifdef HETEROLLM_WITH_TAPA
            if (indexer == "fpga_router") return compose_pipe(quant, make_fpga_moe_router(score, topk), ffn);
            return compose_pipe(quant, make_fpga_moe(score, topk, ffn));
#else
            throw NotImplementedError("moe: indexer=" + indexer + " needs a build with TAPA=1");
#endif
        }
        if (indexer == "fused") return compose_pipe(quant, fuse(score, topk, "compute_rel+retrieval"), ffn);
        if (indexer != "separate") throw FormatError("moe: unknown indexer '" + indexer + "'");
        return compose_pipe(quant, score, topk, ffn);
    };
    e.example_inputs = [](Pipeline& p, const runtime::Env& env, uint64_t seed, const runtime::Params& params) {
        const Dims d(params);
        const size_t N = static_cast<size_t>(env_get(env, "tokens", 4));
        auto& b = p.get<ExpertBank>();
        // Experts 0..R-1 are resident (the kernel testbench's weight distribution).
        b.assign(random_int16(d.R * d.I * d.H, seed, 1000), {d.R, d.I, d.H});
        b.assign_field<int16_t>(1, random_int16(d.R * d.I * d.H, seed + 1, 1000), {d.R, d.I, d.H});
        b.assign_field<int16_t>(2, random_int16(d.R * d.H * d.I, seed + 2, 1000), {d.R, d.H, d.I});
        std::vector<int32_t> ids(d.R);
        for (size_t r = 0; r < d.R; ++r) ids[r] = static_cast<int32_t>(r);
        b.assign_field<int32_t>(3, ids, {d.R});
        b.assign_field<float>(4, random_floats(d.E * d.H, seed + 3, -0.1f, 0.1f), {d.E, d.H});
        auto bias = random_floats(d.E, seed + 4, -0.01f, 0.01f);
        // route_to_resident: bias the first top_k / groups resident experts into the selection.
        if (params.geti("route_to_resident", 0))
            for (size_t r = 0; r < std::min(d.R, d.k / d.groups); ++r) bias[r] = 10.0f - static_cast<float>(r);
        b.assign_field<float>(5, bias, {d.E});
        const float ws = 1.0f / 32767.0f;
        b.assign_field<float>(6, std::vector<float>{ws, 0.0f, ws, 0.0f, ws, 0.0f}, {6});
        // The prologue's global int16 quantization of the hidden states. requests = n, locality = a:
        // token t belongs to request t % n, and its hidden state mixes the request's topic vector
        // (weight sqrt(a)) with its own noise (sqrt(1 - a)), so tokens of a request share experts
        // (a = 0.7: 2.9 of 8 against 0.4 across requests, as routed here).
        auto x = random_floats(N * d.H, seed + 5);
        const size_t nreq = static_cast<size_t>(std::max<int64_t>(0, params.geti("requests", 0)));
        const float loc = static_cast<float>(params.get("locality", 0.0));
        if (nreq > 0 && loc > 0.0f) {
            if (loc > 1.0f) throw FormatError("moe: locality must be in [0, 1]");
            const auto topic = random_floats(nreq * d.H, seed + 6);
            const float wt = std::sqrt(loc), wn = std::sqrt(1.0f - loc);
            for (size_t t = 0; t < N; ++t)
                for (size_t i = 0; i < d.H; ++i) x[t * d.H + i] = wt * topic[(t % nreq) * d.H + i] + wn * x[t * d.H + i];
        }
        float mx = 0.0f;
        for (float v : x) mx = std::max(mx, std::fabs(v));
        const float xs = mx > 0.0f ? mx / 32767.0f : 1.0f, inv = 1.0f / xs;
        std::vector<int16_t> xq(N * d.H);
        for (size_t i = 0; i < xq.size(); ++i) xq[i] = quantize_global(x[i], inv);
        auto& tb = p.get<TokenBatch>();
        tb.assign(x, {N, d.H});
        tb.assign_field<int16_t>(1, xq, {N, d.H});
        tb.assign_field<float>(2, std::vector<float>{xs}, {1});
    };
    e.detect_env = [](Pipeline& p) { return runtime::Env{{"tokens", static_cast<int64_t>(p.get<TokenBatch>().tokens())}}; };
    runtime::Registry::get().add(std::move(e));
}

}  // namespace moe
}  // namespace lib
}  // namespace heterollm
