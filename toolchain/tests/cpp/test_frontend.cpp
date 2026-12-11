// Development interface: type checking, check_format, location checking,
// move/copy semantics, location-based dispatch, plan migration, perf counting
// and stage fusion, on a small four-stage MPP.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "heterollm/heterollm.h"

using namespace heterollm;

namespace toy {

struct Mem : Memory<float> {};      // [L, D]
struct Idx : MemoryIndex<float> {};  // [L, D] = 2 * Mem
struct FP8Index : MemoryIndex<uint8_t> {};
struct Q : InputQuery<float> {};     // [D]
struct Sc : Score<float> {};         // [L]
struct Ids : RetIndex<int32_t> {};   // [1]
struct Res : Output<float> {};       // [D] = Mem row with the best score

struct Prep : PrepareMem<Mem, Idx> {
    void run_ref_kernel(const Mem& m, Idx& i) override {
        i.resize(m.shape());
        for (size_t k = 0; k < m.numel(); ++k) i.data(here())[k] = 2 * m.data(here())[k];
    }
};

struct Rel : ComputeRel<Idx, Q, Sc> {
    int native_calls = 0;
    bool enable_df = false;
    explicit Rel(bool df = false) : enable_df(df) {
        if (df) declare_native({Location::DF});
    }
    void check_format(const Idx& i, const Q& q) const override {
        if (i.dim(1) % 2) throw FormatError("index width must be even");
        q.check_format();
    }
    void run_ref_kernel(const Idx& i, const Q& q, Sc& s) override {
        size_t L = i.dim(0), D = i.dim(1);
        s.resize({L});
        for (size_t l = 0; l < L; ++l) {
            float a = 0;
            for (size_t d = 0; d < D; ++d) a += i.data(here())[l * D + d] * q.data(here())[d];
            s.data(here())[l] = a;
        }
        HL_PERF_OPS(MAC, float, L * D);
    }
    void run_df_kernel(const Idx& i, const Q& q, Sc& s) override {
        ++native_calls;
        run_ref_kernel(i, q, s);
    }
};
struct RelFP8 : ComputeRel<FP8Index, Q, Sc> {
    void run_ref_kernel(const FP8Index&, const Q&, Sc&) override {}
};

struct ArgMax : Retrieval<Sc, NoData, Ids, NoData, RetMode::INDEX> {
    void run_ref_kernel(const Sc& s, Ids& r) override {
        r.resize({1});
        size_t best = 0;
        for (size_t l = 1; l < s.numel(); ++l)
            if (s.data(here())[l] > s.data(here())[best]) best = l;
        r.data(here())[0] = static_cast<int32_t>(best);
    }
};

struct Gather : ApplyMem<Mem, Ids, NoData, Q, Res, RetMode::INDEX> {
    void run_ref_kernel(const Mem& m, const Ids& r, const Q&, Res& o) override {
        size_t D = m.dim(1);
        o.resize({D});
        for (size_t d = 0; d < D; ++d) o.data(here())[d] = m.data(here())[r.data(here())[0] * D + d];
    }
};

Pipeline make(bool df_native = false) {
    return compose_pipe(std::make_shared<Prep>(), std::make_shared<Rel>(df_native), std::make_shared<ArgMax>(),
                        std::make_shared<Gather>());
}

void fill(Pipeline& p, size_t D = 2) {
    std::vector<float> m;
    for (size_t l = 0; l < 4; ++l)
        for (size_t d = 0; d < D; ++d) m.push_back(static_cast<float>((l * 7 + d * 3) % 5));
    p.get<Mem>().assign(m, {4, D});
    std::vector<float> q(D, 1.0f);
    p.get<Q>().assign(q, {D});
}

/// The paper's DSA-style mapping: PrepareMem/ApplyMem dense, ComputeRel/Retrieval dataflow.
Plan mixed_plan() {
    Plan p;
    p.stages = {{"prepare_mem", Location::DENSE}, {"compute_rel", Location::DF}, {"retrieval", Location::DF},
                {"apply_mem", Location::DENSE}};
    p.data = {{"memory", Location::DENSE}, {"input_query", Location::DENSE}, {"output", Location::DENSE}};
    return p;
}

}  // namespace toy

using namespace toy;

TEST_CASE("compose_pipe rejects mismatched data types at compile time") {
    static_assert(is_composable_v<Prep, Rel, ArgMax, Gather>);
    // MemoryIndex<float> produced, FP8Index expected: unbound input (Fig. 5, type checking).
    static_assert(!is_composable_v<Prep, RelFP8, ArgMax, Gather>);
    // A stage may not consume data produced by a later stage.
    static_assert(!is_composable_v<Rel, Prep, ArgMax, Gather>);
    // Fusing ComputeRel and Retrieval hides the intermediate Score.
    static_assert(std::is_same_v<Fused<Rel, ArgMax>::inputs, std::tuple<Idx, Q>>);
    static_assert(std::is_same_v<Fused<Rel, ArgMax>::outputs, std::tuple<Ids>>);
    auto p = make();
    CHECK(p.slots().size() == 6);
    CHECK(p.memory_phase(0));   // PrepareMem runs in read_memory
    CHECK(!p.memory_phase(1));
    CHECK(p.slot("memory_index").persistent);
    CHECK(!p.slot("score").persistent);
}

TEST_CASE("check_format rejects an odd-length MemoryIndex at runtime") {
    auto p = make();
    fill(p, 3);
    p.read_memory();
    CHECK_THROWS_AS(p.forward(), FormatError);
    fill(p, 2);
    p.read_memory();
    CHECK_NOTHROW(p.forward());
}

TEST_CASE("location checking requires explicit move or copy (Fig. 5)") {
    auto p = make();
    Plan plan = p.complete(mixed_plan());
    auto v = p.violations(plan);
    REQUIRE(v.size() == 3);  // memory_index -> DF, input_query -> DF, ret_index -> DENSE
    CHECK_THROWS_AS(p.apply_plan(plan), LocationError);

    plan.comm["memory_index"] = {CommKind::MOVE, Location::DF};
    plan.comm["ret_index"] = {CommKind::MOVE, Location::DENSE};
    // input_query is consumed on both devices: a move leaves ApplyMem without it, a copy does not.
    plan.comm["input_query"] = {CommKind::MOVE, Location::DF};
    CHECK(p.violations(plan).size() == 1);
    plan.comm["input_query"] = {CommKind::COPY, Location::DF};
    CHECK(p.violations(plan).empty());
    CHECK(p.insert_transfers(mixed_plan()) == plan);
    plan.comm["score"] = {CommKind::COPY, Location::DF};  // transfer to where it already is
    CHECK(p.violations(plan).size() == 1);
}

TEST_CASE("move releases the source copy, copy keeps it") {
    Idx a;
    a.assign({1, 2, 3, 4}, {2, 2}, Location::DENSE);
    a.copy(Location::DENSE, Location::DF);
    CHECK(a.residency() == std::vector<Location>{Location::DENSE, Location::DF});
    a.move(Location::DF, Location::HOST);
    CHECK(a.residency() == std::vector<Location>{Location::HOST, Location::DENSE});
    CHECK(a.to_vector() == std::vector<float>{1, 2, 3, 4});
    CHECK_THROWS_AS(a.move(Location::DF, Location::DENSE), LocationError);  // nothing on DF
    CHECK_THROWS_AS(a.data(Location::DF), LocationError);
}

TEST_CASE("change records: a stage rerun on the same input versions marks its output unchanged; new inputs never") {
    auto prep = std::make_shared<Prep>();
    Mem a, b;
    Idx idx;
    a.assign({1, 2, 3, 4}, {2, 2});
    b.assign({1, 2, 3, 4}, {2, 2});
    CHECK(a.version() != b.version());  // versions are process-wide: no two objects share one
    prep->execute(a, idx);
    const uint64_t v1 = idx.version();
    prep->execute(a, idx);  // the same input version, device and kernel
    CHECK(idx.version() != v1);
    CHECK(idx.changed_from(v1) == DataBase::kUnchanged);
    // Fresh inputs (a profiler's next sweep point) whose own history matches a's step by step:
    // the output may differ, and a kernel caching it by version must re-pack.
    Mem c;
    c.assign({5, 6, 7, 8}, {2, 2});
    const uint64_t v2 = idx.version();
    prep->execute(c, idx);
    CHECK(idx.changed_from(v2) == 0);
    Idx other;
    other.assign({0, 0, 0, 0}, {2, 2});
    CHECK(other.changed_from(idx.version()) == 0);  // another object's version
}

TEST_CASE("execute checks residency and dispatches by location") {
    auto rel = std::make_shared<Rel>(/*df native*/ true);
    Idx idx;
    Q q;
    Sc s;
    idx.assign({1, 1, 2, 2}, {2, 2}, Location::DF);
    q.assign({1, 1}, {2}, Location::DENSE);
    rel->set_device(Location::DF);
    CHECK_THROWS_AS(rel->execute(idx, q, s), LocationError);  // query not on DF
    q.copy(Location::DENSE, Location::DF);
    rel->execute(idx, q, s);
    CHECK(rel->native_calls == 0);  // emulated DF: native kernels need the real device handler
    struct RealDF : EmulatedHandler {
        RealDF() : EmulatedHandler(Location::DF) {}
        bool emulated() const override { return false; }
    };
    UnifiedRuntime::get().set_handler(std::make_shared<RealDF>());
    rel->execute(idx, q, s);
    CHECK(rel->native_calls == 1);  // native dataflow kernel
    CHECK(s.residency() == std::vector<Location>{Location::DF});  // outputs inherit the producer's placement
    CHECK(s.to_vector() == std::vector<float>{2, 4});

    // DENSE has no native kernel: the functional definition runs while the device is emulated ...
    idx.copy(Location::DF, Location::DENSE);
    rel->set_device(Location::DENSE);
    rel->execute(idx, q, s);
    CHECK(rel->native_calls == 1);
    CHECK(rel->impl(Location::DENSE) == KernelImpl::EMULATED);

    // ... and is refused on a real device.
    struct RealDense : EmulatedHandler {
        RealDense() : EmulatedHandler(Location::DENSE) {}
        bool emulated() const override { return false; }
        std::string name() const override { return "fakegpu"; }
    };
    UnifiedRuntime::get().set_handler(std::make_shared<RealDense>());
    CHECK(UnifiedRuntime::get().system_signature() == "fakegpu+emulated");
    CHECK_THROWS_AS(rel->execute(idx, q, s), NotImplementedError);
    UnifiedRuntime::get().reset();
}

TEST_CASE("a mixed plan matches the host reference and plan switches migrate persistent data") {
    auto p = make();
    fill(p);
    p.read_memory();
    p.forward();
    auto ref = p.get<Res>().to_vector();

    p.apply_plan(p.insert_transfers(mixed_plan()));
    CHECK(p.get<Idx>().residency() == std::vector<Location>{Location::DF});  // migrated, not rebuilt
    auto st = p.forward();
    CHECK(p.get<Res>().to_vector() == ref);
    bool ret_index_moved = false;
    for (auto& t : st.transfers) ret_index_moved |= t.tag == "ret_index" && t.src == Location::DF;
    CHECK(ret_index_moved);
    CHECK(p.get<Res>().residency() == std::vector<Location>{Location::DENSE});
}

TEST_CASE("perf session records slot traffic and annotated operations") {
    auto p = make();
    fill(p);
    perf::Session s;
    {
        perf::Scope scope(s);
        p.read_memory();
        p.forward();
    }
    auto& rel = s.stages.at("compute_rel");
    CHECK(rel.ops.at("f32.mac") == 4 * 2);
    CHECK(rel.offchip.at("memory_index").read == 4 * 2 * sizeof(float));
    CHECK(rel.offchip.at("score").write == 4 * sizeof(float));
    CHECK(s.stages.at("prepare_mem").offchip.at("memory").read == 4 * 2 * sizeof(float));
}

TEST_CASE("a fused stage reproduces the unfused pipeline") {
    auto fused = compose_pipe(std::make_shared<Prep>(), fuse(std::make_shared<Rel>(), std::make_shared<ArgMax>()),
                              std::make_shared<Gather>());
    auto plain = make();
    fill(fused);
    fill(plain);
    CHECK(fused.slots().size() == 5);  // no Score slot
    for (auto* p : {&fused, &plain}) {
        p->read_memory();
        p->forward();
    }
    CHECK(fused.get<Res>().to_vector() == plain.get<Res>().to_vector());
    CHECK(fused.stages()[1]->covers() == std::vector<StageKind>{StageKind::COMPUTE_REL, StageKind::RETRIEVAL});
}
