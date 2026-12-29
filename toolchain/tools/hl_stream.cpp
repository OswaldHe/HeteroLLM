/**
 * @file hl_stream.cpp
 * @brief MoE layer under a token stream (runtime/stream.h): tokens of independent
 *        requests arrive over time; the dense-only, static and dynamic policies
 *        process them as they come. Times every policy on the devices installed
 *        and checks every policy's outputs against one full batch on the dense unit.
 *
 *   hl_stream [--tokens 128] [--resident 32] [--arrival burst,poisson:<mean us>,uniform:<gap us>,...]
 *             [--requests 32 --locality 0.7]  (token t from request t % requests: shared experts)
 *             [--seed 1] [--policies dense_only,static,dynamic] [--route-cap 16] [--apply-cap 0]
 *             [--no-steal] [--repeat 3] [--bitstream <moe_router.xclbin>] [--out result.json]
 *             [--ffn-bitstream <moe_gffn.xclbin>]
 *
 * With HIP=1 the dense unit is the GPU; with TAPA=1 and --bitstream the DF unit is the
 * U55C router kernel (HETEROLLM_XRT_DEVICE: XRT device index). Without them the units are
 * emulated on the host (functional check only). --ffn-bitstream instead loads the U55C's
 * grouped expert FFN (one bitstream at a time): the router stays on the GPU, and a policy
 * with +split runs each group's expert FFNs split between the GPU and the U55C (ffn="split").
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "heterollm/runtime/devices.h"
#include "heterollm/runtime/stream.h"
#include "moe.h"

using namespace heterollm;
namespace rt = heterollm::runtime;
using lib::moe::TokenStream;

namespace {

struct Args {
    int64_t tokens = 128, resident = 32, repeat = 3, requests = 0;
    double locality = 0.0;
    uint64_t seed = 1;
    std::string arrival = "burst", policies = "dense_only,static,dynamic", bitstream, ffn_bitstream, out;
    size_t route_cap = 16, apply_cap = 0;
    bool steal = true;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(k + " needs a value");
            return argv[++i];
        };
        if (k == "--tokens") a.tokens = std::stoll(val());
        else if (k == "--resident") a.resident = std::stoll(val());
        else if (k == "--requests") a.requests = std::stoll(val());
        else if (k == "--locality") a.locality = std::stod(val());
        else if (k == "--repeat") a.repeat = std::stoll(val());
        else if (k == "--seed") a.seed = std::stoull(val());
        else if (k == "--arrival") a.arrival = val();
        else if (k == "--policies") a.policies = val();
        else if (k == "--bitstream") a.bitstream = val();
        else if (k == "--ffn-bitstream") a.ffn_bitstream = val();
        else if (k == "--out") a.out = val();
        else if (k == "--route-cap") a.route_cap = std::stoul(val());
        else if (k == "--apply-cap") a.apply_cap = std::stoul(val());
        else if (k == "--no-steal") a.steal = false;
        else throw std::invalid_argument("unknown argument " + k);
    }
    return a;
}

std::vector<double> arrivals(const std::string& spec, size_t n, uint64_t seed) {
    std::vector<double> a(n, 0.0);
    const auto colon = spec.find(':');
    const std::string kind = spec.substr(0, colon);
    const double us = colon == std::string::npos ? 0.0 : std::stod(spec.substr(colon + 1));
    std::mt19937_64 g(seed);
    std::exponential_distribution<double> exp(us > 0 ? 1.0 / us : 1.0);
    for (size_t i = 1; i < n; ++i) {
        if (kind == "burst") a[i] = 0.0;
        else if (kind == "uniform") a[i] = a[i - 1] + us;
        else if (kind == "poisson") a[i] = a[i - 1] + exp(g);
        else throw std::invalid_argument("arrival must be burst, poisson:<us> or uniform:<us>");
    }
    return a;
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    size_t p = 0;
    while (p <= s.size()) {
        const size_t e = std::min(s.find(',', p), s.size());
        if (e > p) v.push_back(s.substr(p, e - p));
        p = e + 1;
    }
    return v;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

template <typename F> double time_us(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
        rt::register_library();
        if (!a.bitstream.empty() && !a.ffn_bitstream.empty())
            throw std::invalid_argument("--bitstream and --ffn-bitstream: one bitstream at a time");
        const bool gpu = hip::available(), fpga = tapa_df::available() && !a.bitstream.empty(),
                   fpga_ffn = tapa_df::available() && !a.ffn_bitstream.empty();
        if (gpu) hip::install(0);
        if (fpga) tapa_df::install("u55c", a.bitstream);
        if (fpga_ffn) tapa_df::install("u55c", a.ffn_bitstream);

        rt::Params p;
        p.num = {{"resident", static_cast<double>(a.resident)}, {"requests", static_cast<double>(a.requests)},
                 {"locality", a.locality}};
        rt::Params pf = p, pd = p;
        pf.str["indexer"] = fpga ? "fpga_router" : "fused";
        pd.str["indexer"] = "fused";
        auto& e = rt::Registry::get().at("moe");
        Pipeline src = e.make(pf), alt = e.make(pd);
        const size_t N = static_cast<size_t>(a.tokens);
        e.example_inputs(src, {{"tokens", a.tokens}}, a.seed, pf);
        Plan plan = src.uniform_plan(Location::DENSE);
        if (!fpga_ffn) plan.stages["compute_rel+retrieval"] = Location::DF;  // the router on the DF unit (or emulated)
        src.apply_plan(src.insert_transfers(plan));
        src.read_memory();
        auto& table = src.get<lib::moe::RouterTable>();
        auto& bank = src.get<lib::moe::ExpertBank>();
        auto& tokens = src.get<lib::moe::TokenBatch>();
        for (Location l : {Location::DENSE, Location::DF})
            if (!table.resident_on(l) && !(fpga_ffn && l == Location::DF)) table.copy(table.residency().front(), l, "stream:table");
        TokenStream ts(tokens, table, bank, fpga_ffn ? nullptr : src.stages().at(1), alt.stages().at(1), src.stages().at(2));
        auto grouped_ffn = std::make_shared<lib::moe::ExpertFFN>(true);
        std::shared_ptr<lib::moe::ExpertFFN> split_ffn;
#ifdef HETEROLLM_WITH_TAPA
        if (fpga_ffn) {
            split_ffn = std::make_shared<lib::moe::ExpertFFN>(true);
            split_ffn->set_fpga(std::make_shared<lib::moe::FpgaGroupedFFN>());
        }
#endif
        std::set<int32_t> resident;
        for (int32_t id : bank.field_to_vector<int32_t>(3)) resident.insert(id);
        rt::StreamOps ops = ts.ops();

        // Warm-up (host clocks, kernels, resident router keys), then per-size latency models.
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
        while (std::chrono::steady_clock::now() < until) {
            ops.dense({0});
            if (ops.front_df) ops.front_df({0}), ops.back({0});  // back: FFNs of DF-routed tokens
        }
        if (split_ffn) {  // the experts' lane layout to the U55C's HBM, and both sides' cost models
            ts.set_dense_ffn(split_ffn);
            std::vector<size_t> all(N);
            std::iota(all.begin(), all.end(), 0);
            for (int r = 0; r < 5; ++r) ops.dense(all);
            ts.set_dense_ffn(src.stages().at(2));
            ts.clear();
        }
        rt::StreamPolicy model;
        // sizes 1, 2, 4, ... doubling, the last point at N (also when N is not a power of 2)
        for (size_t n = 1; n <= N; n = n < N ? std::min(n * 2, N) : N + 1) {
            std::vector<size_t> q(n);
            std::iota(q.begin(), q.end(), 0);
            std::vector<double> df, back, dense;
            const int reps = n <= 32 ? 5 : 2;
            // untimed first: a new size grows the units' buffers (and, poisoned, fills them)
            if (ops.front_df) ops.front_df(q), ops.back(q);
            ops.dense(q);
            for (int r = 0; r < reps; ++r) {
                if (ops.front_df) {
                    df.push_back(time_us([&] { ops.front_df(q); }));
                    back.push_back(time_us([&] { ops.back(q); }));
                }
                dense.push_back(time_us([&] { ops.dense(q); }));
            }
            const double nd = static_cast<double>(n);
            if (!df.empty()) model.front_df.points.emplace_back(nd, median(df));
            if (!back.empty()) model.back.points.emplace_back(nd, median(back));
            model.front_dense.points.emplace_back(nd, std::max(1.0, median(dense) - median(back)));
            std::fprintf(stderr, "model n=%zu: front df %.1f us, back %.1f us, front+back dense %.1f us\n", n, median(df),
                         median(back), median(dense));
        }
        ts.clear();

        // Reference: one full batch through the dense unit.
        rt::StreamPolicy ref_pol = model;
        ref_pol.kind = rt::StreamPolicy::Kind::DENSE_ONLY;
        const std::vector<double> burst(N, 0.0);
        const rt::StreamResult ref_run = rt::run_stream(burst, ref_pol, ops);
        const std::vector<float> ref_y = ts.outputs();
        const std::vector<int32_t> ref_ids = ts.expert_ids();
        float ref_max = 0.0f;
        for (float v : ref_y) ref_max = std::max(ref_max, std::fabs(v));

        nlohmann::json out;
        out["tokens"] = N;
        out["resident"] = a.resident;
        out["requests"] = a.requests;
        out["locality"] = a.locality;
        out["seed"] = a.seed;
        out["devices"] = {{"dense", gpu ? "hip" : "emulated"}, {"df", fpga ? "u55c" : fpga_ffn ? "u55c (expert FFN)" : "emulated"}};
        out["full_batch_dense_us"] = ref_run.makespan_us();
        out["model"] = nlohmann::json::object();
        for (const auto& [name, m] : {std::pair<std::string, const rt::BatchLatency*>{"front_df", &model.front_df},
                                      {"front_dense", &model.front_dense}, {"back", &model.back}})
            out["model"][name] = m->points;
        out["scenarios"] = nlohmann::json::array();
        bool ok = true;
        for (const std::string& spec : split(a.arrival)) {
            const std::vector<double> arr = arrivals(spec, N, a.seed);
            nlohmann::json sc;
            sc["arrival"] = spec;
            sc["results"] = nlohmann::json::array();
            for (const std::string& name : split(a.policies)) {
                // policy[+grouped][+split][+reuse][+cap<n>][+wait<us>]: grouped = the expert-grouped FFN,
                // split = the grouped FFN split between the GPU and the U55C (--ffn-bitstream), reuse =
                // back groups by shared resident experts
                rt::StreamPolicy pol = model;
                std::vector<std::string> mods;
                for (size_t p0 = 0; p0 <= name.size();) {
                    const size_t e2 = std::min(name.find('+', p0), name.size());
                    mods.push_back(name.substr(p0, e2 - p0));
                    p0 = e2 + 1;
                }
                pol.kind = rt::StreamPolicy::kind_from(mods[0]);
                pol.route_cap = a.route_cap;
                pol.apply_cap = a.apply_cap;
                pol.steal = a.steal;
                bool grouped = false, use_split = false;
                for (size_t m = 1; m < mods.size(); ++m) {
                    if (mods[m] == "grouped") grouped = true;
                    else if (mods[m] == "split") grouped = use_split = true;
                    else if (mods[m] == "reuse") pol.reuse = true;
                    else if (mods[m].rfind("cap", 0) == 0) pol.apply_cap = std::stoul(mods[m].substr(3));
                    else if (mods[m].rfind("wait", 0) == 0) pol.max_wait_us = std::stod(mods[m].substr(4));
                    else throw std::invalid_argument("unknown policy modifier " + mods[m]);
                }
                // grouped: the grouped FFN for every token (dense_only+grouped: an ablation, the
                // GPU-only baseline with the grouped kernel)
                if (use_split && !split_ffn) continue;  // no --ffn-bitstream
                const auto ffn_of = [&](bool g) {
                    return use_split ? std::static_pointer_cast<BaseStage>(split_ffn)
                           : g       ? std::static_pointer_cast<BaseStage>(grouped_ffn)
                                     : src.stages().at(2);
                };
                ts.set_back_ffn(ffn_of(grouped));
                ts.set_dense_ffn(ffn_of(grouped));
                if (pol.kind != rt::StreamPolicy::Kind::DENSE_ONLY && !ops.front_df) continue;
                std::vector<double> mk, mean, p99;
                nlohmann::json last;
                double err = 0.0, ids_match = 0.0;
                size_t reads = 0, pairs = 0;  // resident expert weight reads of the FFN calls (grouped), (token, expert) pairs
                for (int64_t r = 0; r < a.repeat; ++r) {
                    ts.clear();
                    const rt::StreamResult res = rt::run_stream(arr, pol, ops);
                    mk.push_back(res.makespan_us());
                    mean.push_back(res.mean_latency_us());
                    p99.push_back(res.latency_percentile_us(99));
                    last = res.to_json();
                    if (r == 0) {  // outputs and selections against the full dense batch
                        const auto y = ts.outputs();
                        const auto ids = ts.expert_ids();
                        for (size_t i = 0; i < y.size(); ++i) {  // a non-finite output fails the check
                            const double d = std::fabs(static_cast<double>(y[i]) - static_cast<double>(ref_y[i]));
                            err = std::isfinite(d) ? std::max(err, d) : std::numeric_limits<double>::infinity();
                        }
                        err /= std::max(ref_max, 1e-30f);
                        size_t same = 0;
                        for (size_t i = 0; i < ids.size(); ++i) same += ids[i] == ref_ids[i];
                        ids_match = ids.empty() ? 0.0 : static_cast<double>(same) / static_cast<double>(ids.size());
                        const size_t K = N ? ids.size() / N : 0;
                        for (const rt::StreamGroup& b : res.backs) {
                            std::set<int32_t> used;
                            for (size_t q : b.queries)
                                for (size_t k = 0; k < K; ++k)
                                    if (resident.count(ids[q * K + k])) used.insert(ids[q * K + k]), ++pairs;
                            reads += used.size();
                        }
                    }
                }
                const bool pass = err <= 1e-3 && ids_match >= 0.999;
                ok &= pass;
                last["makespan_us"] = median(mk);
                last["mean_latency_us"] = median(mean);
                last["p99_latency_us"] = median(p99);
                last["makespan_runs_us"] = mk;
                last["output_rel_err"] = err;
                last["ids_match"] = ids_match;
                last["ok"] = pass;
                last["route_cap"] = pol.route_cap;
                last["apply_cap"] = pol.apply_cap ? pol.apply_cap : pol.route_cap;
                last["steal"] = pol.steal;
                last["policy"] = name;
                last["reuse"] = pol.reuse;
                last["max_wait_us"] = pol.max_wait_us;
                last["back_ffn"] = use_split ? "split" : grouped ? "grouped" : "pairs";
                last["expert_reads"] = reads;
                last["expert_pairs"] = pairs;
                std::printf("%-24s tokens %zu arrival %-14s makespan %9.1f us  mean latency %9.1f us  p99 %9.1f us  "
                            "(front on DF %s of %zu)  expert reads %zu of %zu pairs  err %.2e ids %.4f %s\n",
                            name.c_str(), N, spec.c_str(), median(mk), median(mean), median(p99),
                            last["front_on_df"].dump().c_str(), N, reads, pairs, err, ids_match, pass ? "ok" : "CHECK FAILED");
                std::fflush(stdout);
                sc["results"].push_back(last);
            }
            out["scenarios"].push_back(sc);
        }
        if (!a.out.empty()) std::ofstream(a.out) << out.dump(1) << "\n";
        return ok ? 0 : 2;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "hl_stream: %s\n", ex.what());
        return 1;
    }
}
