// Native MoE kernels against the functional definition: HIP kernels (HIP=1)
// and the U55C kernel through TAPA (TAPA=1; csim unless HETEROLLM_MOE_BITSTREAM).
#include <cmath>
#include <map>
#include <cstdlib>
#include <string>

#include "doctest.h"
#include "heterollm/runtime/devices.h"
#include "moe.h"

using namespace heterollm;
using namespace heterollm::lib;

namespace {

struct DeviceGuard {
    ~DeviceGuard() { UnifiedRuntime::get().reset(); }
};

Pipeline run(const runtime::Params& p, size_t tokens, const Plan* plan) {
    auto& e = runtime::Registry::get().at("moe");
    Pipeline pipe = e.make(p);
    e.example_inputs(pipe, {{"tokens", static_cast<int64_t>(tokens)}}, 3, p);
    if (plan) pipe.apply_plan(pipe.insert_transfers(*plan));
    pipe.read_memory();
    pipe.forward();
    return pipe;
}

template <typename T> std::vector<T> field_of(Pipeline& p, const std::string& slot, size_t f = 0) {
    std::vector<T> v(p.data(slot).field(f).numel());
    p.data(slot).read_field_to_host(f, v.data());
    return v;
}

/// max |a - b| <= rel * max |b|
void check_close(const std::vector<float>& a, const std::vector<float>& b, double rel) {
    REQUIRE(a.size() == b.size());
    double err = 0, mag = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::fabs(double(a[i]) - b[i]));
        mag = std::max(mag, std::fabs(double(b[i])));
    }
    CAPTURE(err);
    CAPTURE(mag);
    CHECK(mag > 0);
    CHECK(err <= rel * mag);
}

}  // namespace

TEST_CASE("hw: HIP kernels of the MoE pipeline match the functional definition") {
    if (!hip::available()) {
        MESSAGE("no HIP GPU visible: skipped");
        return;
    }
    runtime::register_library();
    DeviceGuard guard;
    runtime::Params p;
    p.num = {{"hidden", 1024}, {"inter", 512}, {"experts", 64}, {"resident", 48}};
    Pipeline ref = run(p, 16, nullptr);
    hip::install(0);
    Plan dense = ref.uniform_plan(Location::DENSE);
    Pipeline g = run(p, 16, &dense);
    for (auto& s : g.stages()) CHECK(s->impl(Location::DENSE) == KernelImpl::NATIVE);
    CHECK(field_of<int16_t>(g, "memory_index") == field_of<int16_t>(ref, "memory_index"));  // router table
    check_close(field_of<float>(g, "score"), field_of<float>(ref, "score"), 1e-6);
    CHECK(field_of<int32_t>(g, "ret_index") == field_of<int32_t>(ref, "ret_index"));
    check_close(field_of<float>(g, "ret_index", 1), field_of<float>(ref, "ret_index", 1), 1e-5);
    check_close(field_of<float>(g, "output"), field_of<float>(ref, "output"), 1e-3);
}

TEST_CASE("hw: the grouped HIP expert FFN gives the per-pair FFN's outputs bit for bit") {
    if (!hip::available()) {
        MESSAGE("no HIP GPU visible: skipped");
        return;
    }
    runtime::register_library();
    DeviceGuard guard;
    hip::install(0);
    // route_to_resident: every token picks the first resident experts (chunks of 16 pairs per
    // expert); without it, few pairs share an expert; the second case is the paper-size layer.
    for (const auto& [num, tokens] :
         {std::pair<std::map<std::string, double>, size_t>{{{"hidden", 1024}, {"inter", 512}, {"experts", 64}, {"resident", 16},
                                                            {"route_to_resident", 1}}, 37},
          {{{"hidden", 1024}, {"inter", 512}, {"experts", 64}, {"resident", 16}}, 37},
          {{{"resident", 32}}, 48}}) {
        runtime::Params p;
        p.num = num;
        CAPTURE(tokens);
        Plan dense;
        {
            Pipeline probe = runtime::Registry::get().at("moe").make(p);
            dense = probe.uniform_plan(Location::DENSE);
        }
        Pipeline a = run(p, tokens, &dense);
        p.str["ffn"] = "grouped";
        Pipeline g = run(p, tokens, &dense);
        CHECK(field_of<int32_t>(g, "ret_index") == field_of<int32_t>(a, "ret_index"));
        CHECK(field_of<float>(g, "output") == field_of<float>(a, "output"));
    }
}

#ifdef HETEROLLM_WITH_TAPA
TEST_CASE("hw: the U55C MoE kernel (router + top-k + expert FFNs) matches the functional definition") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_MOE_BITSTREAM");
    runtime::Params p;  // the kernel's configuration; experts 0..3 resident and routed to (its testbench)
    p.num = {{"resident", 4}, {"route_to_resident", 1}};
    Pipeline ref = run(p, 2, nullptr);
    tapa_df::install("u55c", bit ? bit : "");
    p.str["indexer"] = "fpga";
    Plan plan = ref.uniform_plan(Location::HOST);
    for (const char* s : {"compute_rel", "retrieval", "apply_mem"}) plan.stages.erase(s);
    plan.stages["compute_rel+retrieval+apply_mem"] = Location::DF;
    Pipeline f = run(p, 2, &plan);
    CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
    check_close(field_of<float>(f, "output"), field_of<float>(ref, "output"), 1e-3);
}

TEST_CASE("hw: the U55C MoE router (router + grouped top-k) matches the functional definition") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_MOE_ROUTER_BITSTREAM");
    // The kernel's 256 experts of hidden 7168; two resident experts, routed to (a nonzero output),
    // keep the FFNs small.
    runtime::Params p;
    p.num = {{"resident", 2}, {"route_to_resident", 1}};
    tapa_df::install("u55c", bit ? bit : "");
    runtime::Params pf = p;
    pf.str["indexer"] = "fpga_router";
    auto& e = runtime::Registry::get().at("moe");
    Pipeline f = e.make(pf);
    // Two calls of one stage with other tokens and router keys (a partial tile each): a kernel
    // that stops running after its first call fails the second.
    for (const auto& [tokens, seed] : {std::pair<int64_t, uint64_t>{5, 3}, {3, 4}}) {
        CAPTURE(tokens);
        auto& er = runtime::Registry::get().at("moe");
        Pipeline ref = er.make(p);
        er.example_inputs(ref, {{"tokens", tokens}}, seed, p);
        ref.read_memory();
        ref.forward();
        Plan plan = ref.uniform_plan(Location::HOST);
        plan.stages.erase("compute_rel");
        plan.stages.erase("retrieval");
        plan.stages["compute_rel+retrieval"] = Location::DF;
        e.example_inputs(f, {{"tokens", tokens}}, seed, pf);
        f.apply_plan(f.insert_transfers(plan));
        f.read_memory();
        f.forward();
        CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
        CHECK(field_of<int32_t>(f, "ret_index") == field_of<int32_t>(ref, "ret_index"));
        check_close(field_of<float>(f, "ret_index", 1), field_of<float>(ref, "ret_index", 1), 1e-5);
        check_close(field_of<float>(f, "output"), field_of<float>(ref, "output"), 1e-3);
    }
}
TEST_CASE("hw: the U55C grouped expert FFN (kernels/moe/moe_gffn.h) matches the functional definition") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_MOE_GFFN_BITSTREAM");
    tapa_df::install("u55c", bit ? bit : "");
    // Two resident experts every token selects (route_to_resident): ten tokens are two or more
    // passes of each expert (the last one partial), each token's second expert added to its first
    // one's row. Then three tokens: a kernel that stops running after its first call fails the second.
    runtime::Params p;
    p.num = {{"resident", 2}, {"route_to_resident", 1}};
    moe::FpgaGroupedFFN ffn;
    for (const auto& [tokens, seed] : {std::pair<int64_t, uint64_t>{10, 3}, {3, 4}}) {
        CAPTURE(tokens);
        auto& e = runtime::Registry::get().at("moe");
        Pipeline ref = e.make(p);
        e.example_inputs(ref, {{"tokens", tokens}}, seed, p);
        ref.read_memory();
        ref.forward();
        auto& bank = ref.get<moe::ExpertBank>();
        auto& x = ref.get<moe::TokenBatch>();
        const auto ids = field_of<int32_t>(ref, "ret_index");
        const auto rw = field_of<float>(ref, "ret_index", 1);
        const auto res = bank.field_to_vector<int32_t>(3);
        std::map<int32_t, int32_t> slot;
        for (size_t r = 0; r < res.size(); ++r) slot[res[r]] = static_cast<int32_t>(r);
        const size_t N = static_cast<size_t>(tokens), K = ids.size() / N;
        std::vector<moe::FpgaGroupedFFN::Pair> pairs;
        for (size_t t = 0; t < N; ++t)
            for (size_t k = 0; k < K; ++k)
                if (slot.count(ids[t * K + k])) pairs.push_back({static_cast<int32_t>(t), slot[ids[t * K + k]], rw[t * K + k]});
        CHECK(pairs.size() == 2 * N);
        const auto xq = x.field_to_vector<int16_t>(1);
        std::vector<float> y(N * bank.hidden(), std::nanf(""));
        ffn.run(bank, xq.data(), x.field_to_vector<float>(2).at(0), N, pairs, y.data());
        check_close(y, field_of<float>(ref, "output"), 1e-3);
    }
}
TEST_CASE("hw: the expert-split MoE FFN (GPU grouped kernel + U55C) matches the functional definition") {
    if (!hip::available()) {
        MESSAGE("no HIP GPU visible: skipped");
        return;
    }
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_MOE_GFFN_BITSTREAM");
    hip::install(0);
    tapa_df::install("u55c", bit ? bit : "");
    // Two resident experts every token selects (6 tokens each); the cost model puts one of them on
    // the FPGA: 150 + 500 us there (its passes x PASS_US + 6 x 5) and 150 + 390 for the other one
    // on the GPU, plus the host's 100 + 6 x 3.5 around them, against 150 + 2 x 390 us for both on
    // the GPU; both on the FPGA would take 150 + 2 x 500 us.
    const size_t passes = (6 + moe::FpgaGroupedFFN::tokens_per_pass() - 1) / moe::FpgaGroupedFFN::tokens_per_pass();
    setenv("HETEROLLM_MOE_SPLIT_PASS_US", std::to_string(470.0 / static_cast<double>(passes)).c_str(), 1);
    runtime::Params p;
    p.num = {{"resident", 2}, {"route_to_resident", 1}};
    runtime::Params ps = p;
    ps.str["ffn"] = "split";
    Pipeline ref = run(p, 6, nullptr);
    auto& e = runtime::Registry::get().at("moe");
    Pipeline s = e.make(ps);
    e.example_inputs(s, {{"tokens", 6}}, 3, ps);
    s.apply_plan(s.insert_transfers(s.uniform_plan(Location::DENSE)));
    s.read_memory();
    s.forward();
    auto* ffn = dynamic_cast<moe::ExpertFFN*>(s.stages().back().get());
    REQUIRE(ffn);
    CHECK(ffn->last_split() == std::pair<size_t, size_t>{6, 12});
    check_close(field_of<float>(s, "output"), field_of<float>(ref, "output"), 1e-3);
}
#endif
