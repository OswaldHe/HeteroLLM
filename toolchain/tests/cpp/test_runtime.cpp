// Runtime scheduling: strategy retrieval from the dispatch strategy database
// and plan switching while decoding grows the sequence.
#include "doctest.h"
#include "dsa.h"

using namespace heterollm;
using runtime::Deployment;
using runtime::StrategyDB;

TEST_CASE("decoding switches the mapping exactly once when seq_len crosses the database boundary") {
    runtime::register_library();
    runtime::Params params;
    params.num = {{"d_latent", 32}, {"d_index", 16}, {"index_heads", 4}, {"heads", 2}, {"top_k", 16}};
    Deployment dep("dsa", params);
    Pipeline& pipe = dep.pipeline();

    Plan het;
    het.stages = {{"prepare_mem", Location::DENSE}, {"compute_rel", Location::DF}, {"retrieval", Location::DF},
                  {"apply_mem", Location::DENSE}};
    het.data = {{"memory", Location::DENSE}, {"input_query", Location::DENSE}, {"output", Location::DENSE}};
    het = pipe.insert_transfers(het);
    StrategyDB db;
    db.pipeline = "dsa";
    db.entries.push_back({{{"seq_len", {0, 104}}}, pipe.uniform_plan(Location::DENSE), 0.0, "modeled"});
    db.entries.push_back({{{"seq_len", {104, -1}}}, het, 0.0, "modeled"});
    db = StrategyDB::from_json(db.to_json());  // round trip through the on-disk format
    REQUIRE(db.lookup({{"seq_len", 103}})->plan == pipe.uniform_plan(Location::DENSE));
    REQUIRE(db.lookup({{"seq_len", 104}})->plan == het);
    dep.set_strategy(db);

    Pipeline ref = runtime::Registry::get().at("dsa").make(params);
    auto kv_all = lib::random_floats(110 * 32, 1);
    const size_t D = 32;
    for (size_t L = 100; L < 110; ++L) {  // one new token per decoding step
        std::vector<float> kv(kv_all.begin(), kv_all.begin() + long(L * D));
        for (Pipeline* p : {&pipe, &ref}) {
            runtime::Registry::get().at("dsa").example_inputs(*p, {{"seq_len", 1}}, 3, params);  // query
            p->get<lib::dsa::LatentKV>().assign(kv, {1, L, D});
        }
        dep.read_memory();
        dep.forward();
        ref.read_memory();
        ref.forward();
        CHECK(pipe.get<lib::dsa::AttnOut>().to_vector() == ref.get<lib::dsa::AttnOut>().to_vector());
        CHECK(pipe.plan() == (L < 104 ? pipe.uniform_plan(Location::DENSE) : het));
    }
    auto* s = dep.scheduler();
    CHECK(s->switches() == 2);         // initial placement + one switch
    CHECK(s->lookups() == 2);          // the database is only queried when leaving the current range
    CHECK(s->skipped() == 18);
    CHECK(s->switch_log().back().at("seq_len") == 104);
}
