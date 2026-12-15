// Token-stream scheduling (runtime/stream.h): the policies' structure with timed stand-in
// work, and the MoE adapter's outputs against one full batch on emulated devices.
#include <chrono>
#include <set>
#include <thread>

#include "doctest.h"
#include "heterollm/runtime/stream.h"
#include "moe.h"

using namespace heterollm;
namespace rt = heterollm::runtime;

namespace {

void busy_us(double us) {  // stand-in device work
    std::this_thread::sleep_for(std::chrono::duration<double, std::micro>(us));
}

rt::StreamPolicy model(rt::StreamPolicy::Kind k) {
    rt::StreamPolicy p;
    p.kind = k;
    p.route_cap = 4;
    p.front_df.points = {{1, 200}, {16, 500}};
    p.front_dense.points = {{1, 1000}, {16, 2500}};
    p.back.points = {{1, 600}, {16, 3000}};
    return p;
}

rt::StreamOps fake_ops(const rt::StreamPolicy& m, std::mutex& mu, std::vector<int>& backs) {
    rt::StreamOps o;
    o.front_df = [&](const std::vector<size_t>& q) { busy_us(m.front_df(static_cast<double>(q.size()))); };
    o.back = [&](const std::vector<size_t>& q) {
        busy_us(m.back(static_cast<double>(q.size())));
        std::lock_guard<std::mutex> g(mu);
        for (size_t i : q) ++backs[i];
    };
    o.dense = [&](const std::vector<size_t>& q) {
        busy_us(m.front_dense(static_cast<double>(q.size())) + m.back(static_cast<double>(q.size())));
        std::lock_guard<std::mutex> g(mu);
        for (size_t i : q) ++backs[i];
    };
    o.keys = [](size_t q) { return std::vector<int>{static_cast<int>(q % 3)}; };
    return o;
}

}  // namespace

TEST_CASE("stream: every query runs its stages once, after its arrival, under each policy") {
    const size_t N = 24;
    std::vector<double> arr(N);
    for (size_t i = 0; i < N; ++i) arr[i] = 150.0 * static_cast<double>(i);
    for (auto k : {rt::StreamPolicy::Kind::DENSE_ONLY, rt::StreamPolicy::Kind::STATIC, rt::StreamPolicy::Kind::DYNAMIC}) {
        CAPTURE(rt::StreamPolicy::name(k));
        const rt::StreamPolicy m = model(k);
        std::mutex mu;
        std::vector<int> backs(N, 0);
        const rt::StreamResult r = rt::run_stream(arr, m, fake_ops(m, mu, backs));
        for (size_t i = 0; i < N; ++i) {
            CHECK(backs[i] == 1);
            CHECK(r.done_us[i] >= arr[i]);
        }
        std::set<size_t> seen;
        for (const auto& g : r.groups) {
            CHECK(g.front_start >= arr[g.queries.back()] - 1.0);  // a group starts after its last arrival
            for (size_t q : g.queries) CHECK(seen.insert(q).second);
            if (k == rt::StreamPolicy::Kind::DYNAMIC && g.front == Location::DF) {
                CHECK(g.queries.size() <= m.route_cap);
                CHECK(g.back_start >= g.front_end);
            }
        }
        CHECK(seen.size() == N);
        if (k == rt::StreamPolicy::Kind::STATIC) {  // small groups: the DF front is the faster one
            for (const auto& g : r.groups) CHECK(g.front == Location::DF);
        }
    }
}

TEST_CASE("stream: the dynamic policy overlaps DF front stages with dense back stages") {
    const size_t N = 32;
    const std::vector<double> burst(N, 0.0);
    std::mutex mu;
    std::vector<int> b1(N, 0), b2(N, 0);
    const rt::StreamPolicy dense = model(rt::StreamPolicy::Kind::DENSE_ONLY), dyn = model(rt::StreamPolicy::Kind::DYNAMIC);
    const double t_dense = rt::run_stream(burst, dense, fake_ops(dense, mu, b1)).makespan_us();
    const rt::StreamResult r = rt::run_stream(burst, dyn, fake_ops(dyn, mu, b2));
    // the first routed group's back stage starts while later groups are still routed
    bool overlap = false;
    for (size_t i = 1; i < r.groups.size(); ++i) overlap |= r.groups[i].front_start < r.groups[0].back_end;
    CHECK(overlap);
    CHECK(r.makespan_us() < t_dense);
}

TEST_CASE("stream: reuse groups back calls by shared keys, oldest query first") {
    const size_t N = 24;
    const std::vector<double> burst(N, 0.0);
    std::mutex mu;
    std::vector<int> backs(N, 0);
    rt::StreamPolicy p = model(rt::StreamPolicy::Kind::DYNAMIC);
    p.route_cap = 24;
    p.apply_cap = 8;
    p.reuse = true;
    const rt::StreamResult r = rt::run_stream(burst, p, fake_ops(p, mu, backs));
    for (size_t i = 0; i < N; ++i) CHECK(backs[i] == 1);
    REQUIRE(r.backs.size() == 3);
    for (const auto& b : r.backs) {
        CHECK(b.queries.size() == 8);
        for (size_t q : b.queries) CHECK(q % 3 == b.queries.front() % 3);
    }
    CHECK(r.backs.front().queries.front() == 0);
}

TEST_CASE("stream: reuse lets queries whose keys a group reads anyway join it past apply_cap") {
    const size_t N = 24;
    const std::vector<double> burst(N, 0.0);
    rt::StreamPolicy p = model(rt::StreamPolicy::Kind::DYNAMIC);
    p.route_cap = 24;
    p.apply_cap = 4;
    p.reuse = true;
    std::mutex mu;
    std::vector<std::vector<size_t>> calls;
    rt::StreamOps ops;
    ops.front_df = [](const std::vector<size_t>&) {};
    ops.back = [&](const std::vector<size_t>& q) {
        std::lock_guard<std::mutex> g(mu);
        calls.push_back(q);
    };
    // query q reads key q % 2, and the odd ones key 2 too
    ops.keys = [](size_t q) { return q % 2 ? std::vector<int>{1, 2} : std::vector<int>{0}; };
    const rt::StreamResult r = rt::run_stream(burst, p, ops);
    REQUIRE(r.backs.size() == 2);
    CHECK(r.backs[0].queries.size() == 12);  // the even queries: 4 by the cap, 8 riding along
    for (size_t q : r.backs[0].queries) CHECK(q % 2 == 0);
    CHECK(r.backs[1].queries.size() == 12);
}

TEST_CASE("stream: MoE token groups give the outputs of one full batch") {
    runtime::register_library();
    runtime::Params p;
    p.num = {{"hidden", 64}, {"inter", 32}, {"experts", 16}, {"top_k", 4}, {"groups", 2}, {"resident", 6},
             {"route_to_resident", 1}};
    p.str["indexer"] = "fused";
    auto& e = runtime::Registry::get().at("moe");
    const int64_t N = 11;
    Pipeline full = e.make(p), src = e.make(p), alt = e.make(p);
    e.example_inputs(full, {{"tokens", N}}, 5, p);
    full.read_memory();
    full.forward();
    const auto ref = full.get<lib::moe::MoEOutput>().to_vector();
    const auto ref_ids = full.get<lib::moe::ExpertSel>().to_vector();

    e.example_inputs(src, {{"tokens", N}}, 5, p);
    Plan plan = src.uniform_plan(Location::DENSE);
    plan.stages["compute_rel+retrieval"] = Location::DF;
    src.apply_plan(src.insert_transfers(plan));
    src.read_memory();
    auto& table = src.get<lib::moe::RouterTable>();
    for (Location l : {Location::DENSE, Location::DF})
        if (!table.resident_on(l)) table.copy(table.residency().front(), l);
    lib::moe::TokenStream ts(src.get<lib::moe::TokenBatch>(), table, src.get<lib::moe::ExpertBank>(), src.stages().at(1),
                             alt.stages().at(1), src.stages().at(2));
    const rt::StreamOps ops = ts.ops();
    std::vector<double> arr(static_cast<size_t>(N));
    for (size_t i = 0; i < arr.size(); ++i) arr[i] = 40.0 * static_cast<double>(i);
    for (int v = 0; v < 4; ++v) {
        const auto k = v == 0 ? rt::StreamPolicy::Kind::DENSE_ONLY : v == 1 ? rt::StreamPolicy::Kind::STATIC : rt::StreamPolicy::Kind::DYNAMIC;
        CAPTURE(v);
        rt::StreamPolicy pol = model(k);
        pol.route_cap = 3;
        pol.apply_cap = 5;
        pol.reuse = v == 3;
        pol.max_wait_us = v == 3 ? 200.0 : 0.0;
        ts.clear();
        const rt::StreamResult r = rt::run_stream(arr, pol, ops);
        CHECK(ts.outputs() == ref);
        CHECK(ts.expert_ids() == ref_ids);
        if (k != rt::StreamPolicy::Kind::DENSE_ONLY) CHECK(r.groups.size() > 1);
    }
}
