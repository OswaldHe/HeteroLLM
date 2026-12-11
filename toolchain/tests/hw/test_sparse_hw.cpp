// Native LServe / SeerAttention kernels against the functional definitions:
// HIP kernels on a real GPU (HIP=1) and the LServe page-bound kernel on the
// U55C through TAPA (TAPA=1; csim unless HETEROLLM_LSERVE_BITSTREAM is set).
#include <cstdlib>

#include "doctest.h"
#include "heterollm/runtime/devices.h"
#include "sparse_attention.h"

using namespace heterollm;
using namespace heterollm::lib;

namespace {

struct DeviceGuard {
    ~DeviceGuard() { UnifiedRuntime::get().reset(); }
};

Pipeline run(const std::string& name, runtime::Params p, const Plan* plan, int64_t seq_len = 16384) {
    auto& e = runtime::Registry::get().at(name);
    Pipeline pipe = e.make(p);
    e.example_inputs(pipe, {{"seq_len", seq_len}}, 9, p);
    if (plan) pipe.apply_plan(pipe.insert_transfers(*plan));
    pipe.read_memory();
    pipe.forward();
    return pipe;
}

template <typename T> std::vector<T> out_of(Pipeline& p, const std::string& slot) {
    std::vector<T> v(p.data(slot).field(0).numel());
    p.data(slot).read_field_to_host(0, v.data());
    return v;
}

void check_close(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) CHECK(a[i] == doctest::Approx(b[i]).epsilon(1e-3));
}

}  // namespace

TEST_CASE("hw: HIP kernels of LServe and SeerAttention-R match the functional definitions") {
    if (!hip::available()) {
        MESSAGE("no HIP GPU visible: skipped");
        return;
    }
    runtime::register_library();
    for (std::string spec : {"lserve", "lserve:maxdot", "seer_topk", "seer_threshold", "seer_topk:int", "seer_threshold:int"}) {
        CAPTURE(spec);
        const std::string name = spec.substr(0, spec.find(':'));
        DeviceGuard guard;
        runtime::Params p;
        if (spec.find(':') != std::string::npos) p.str["variant"] = spec.substr(spec.find(':') + 1);
        if (spec == "seer_threshold") p.num["threshold"] = 0.004;  // ~1/256 blocks: a non-empty selection
        Pipeline ref = run(name, p, nullptr);
        hip::install(0);
        Plan dense = ref.uniform_plan(Location::DENSE);
        Pipeline g = run(name, p, &dense);
        for (auto& st : g.stages()) CHECK(st->impl(Location::DENSE) == KernelImpl::NATIVE);
        if (spec != "seer_topk" && spec != "seer_threshold")  // int16 indices are bit-identical
            CHECK(out_of<int16_t>(g, "memory_index") == out_of<int16_t>(ref, "memory_index"));
        CHECK(out_of<int32_t>(g, "ret_index") == out_of<int32_t>(ref, "ret_index"));
        check_close(out_of<float>(g, "output"), out_of<float>(ref, "output"));
    }
}

#ifdef HETEROLLM_WITH_TAPA
TEST_CASE("hw: the U55C LServe-long kernel (variant=maxdot) matches the functional definition") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_LSERVE_LONG_BITSTREAM");
    runtime::Params p;
    p.str = {{"variant", "maxdot"}};
    auto& e = runtime::Registry::get().at("lserve");
    Pipeline ref = e.make(p);
    e.example_inputs(ref, {{"seq_len", 3000}}, 9, p);  // pads to 3200 keys over 5 channels
    ref.read_memory();
    ref.forward();
    tapa_df::install("u55c", bit ? bit : "");
    p.str["indexer"] = "fpga";
    Pipeline f = e.make(p);
    e.example_inputs(f, {{"seq_len", 3000}}, 9, p);
    Plan plan = ref.uniform_plan(Location::HOST);
    plan.stages.erase("compute_rel");
    plan.stages.erase("retrieval");
    plan.stages["compute_rel+retrieval"] = Location::DF;
    f.apply_plan(f.insert_transfers(plan));
    f.read_memory();
    f.forward();
    CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
    CHECK(out_of<int32_t>(f, "ret_index") == out_of<int32_t>(ref, "ret_index"));
    CHECK(out_of<float>(f, "output") == out_of<float>(ref, "output"));
}

TEST_CASE("hw: the U55C SeerAttention kernels (variant=int) match their functional definitions") {
    runtime::register_library();
    for (std::string name : {"seer_threshold", "seer_topk"}) {
        CAPTURE(name);
        DeviceGuard guard;
        const char* bit = std::getenv(name == "seer_topk" ? "HETEROLLM_SEER_TOPK_BITSTREAM" : "HETEROLLM_SEER_THRESHOLD_BITSTREAM");
        runtime::Params p;
        p.num = {{"d_gate", 128}, {"top_k", 32}};
        p.str = {{"variant", "int"}, {"fpga_kernel", "manual"}};
        Pipeline ref = run(name, p, nullptr);
        tapa_df::install("u55c", bit ? bit : "");
        p.str["indexer"] = "fpga";
        Plan plan = ref.uniform_plan(Location::HOST);
        plan.stages.erase("compute_rel");
        plan.stages.erase("retrieval");
        plan.stages["compute_rel+retrieval"] = Location::DF;
        Pipeline f = run(name, p, &plan);
        CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
        CHECK(out_of<int32_t>(ref, "ret_index").size() > 0);
        CHECK(out_of<int32_t>(f, "ret_index") == out_of<int32_t>(ref, "ret_index"));
        CHECK(out_of<float>(f, "output") == out_of<float>(ref, "output"));
    }
}

TEST_CASE("hw: U55C SeerAttention HeteroLLM kernels (variant=int) match their functional definitions") {
    runtime::register_library();
    // 256 gate keys, 261 (padding in the last channels), and the profiled lengths (1024 and 4096
    // gate keys); threshold 0 keeps about half.
    for (int64_t seq_len : {int64_t(16384), int64_t(16384 + 5 * 64), int64_t(65536), int64_t(262144)})
        for (std::string name : {"seer_topk", "seer_threshold"}) {
            CAPTURE(name);
            CAPTURE(seq_len);
            DeviceGuard guard;
            const char* bit = std::getenv(name == "seer_topk" ? "HETEROLLM_SEER_TOPK_HL_BITSTREAM"
                                                              : "HETEROLLM_SEER_THRESHOLD_HL_BITSTREAM");
            runtime::Params p;
            p.num = {{"d_gate", 128}, {"top_k", 32}};
            p.str = {{"variant", "int"}};
            Pipeline ref = run(name, p, nullptr, seq_len);
            tapa_df::install("u55c", bit ? bit : "");
            p.str["indexer"] = "fpga";
            Plan plan = ref.uniform_plan(Location::HOST);
            plan.stages.erase("compute_rel");
            plan.stages.erase("retrieval");
            plan.stages["compute_rel+retrieval"] = Location::DF;
            Pipeline f = run(name, p, &plan, seq_len);
            CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
            CHECK(out_of<int32_t>(ref, "ret_index").size() > 0);
            CHECK(out_of<int32_t>(f, "ret_index") == out_of<int32_t>(ref, "ret_index"));
            CHECK(out_of<float>(f, "output") == out_of<float>(ref, "output"));
        }
}

TEST_CASE("hw: the U55C LServe int8 kernel (pages on chip) matches the int8 definition, also on resident pages") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_LSERVE8_BITSTREAM");
    runtime::Params p;
    p.str = {{"precision", "int8"}};
    Pipeline ref = run("lserve", p, nullptr);
    tapa_df::install("u55c", bit ? bit : "");
    p.str["indexer"] = "fpga";
    Plan plan = ref.uniform_plan(Location::HOST);
    plan.stages.erase("compute_rel");
    plan.stages.erase("retrieval");
    plan.stages["compute_rel+retrieval"] = Location::DF;
    Pipeline f = run("lserve", p, &plan);
    CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
    CHECK(out_of<int32_t>(f, "ret_index") == out_of<int32_t>(ref, "ret_index"));
    CHECK(out_of<float>(f, "output") == out_of<float>(ref, "output"));
    f.forward();  // the pages stay on chip: nothing reloads
    CHECK(out_of<int32_t>(f, "ret_index") == out_of<int32_t>(ref, "ret_index"));
}

TEST_CASE("hw: the U55C LServe page-bound kernel matches the functional definition") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_LSERVE_BITSTREAM");
    runtime::Params p;
    Pipeline ref = run("lserve", p, nullptr);
    tapa_df::install("u55c", bit ? bit : "");
    p.str = {{"indexer", "fpga"}};
    Plan plan = ref.uniform_plan(Location::HOST);
    plan.stages.erase("compute_rel");
    plan.stages.erase("retrieval");
    plan.stages["compute_rel+retrieval"] = Location::DF;
    Pipeline f = run("lserve", p, &plan);
    CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
    CHECK(out_of<int32_t>(f, "ret_index") == out_of<int32_t>(ref, "ret_index"));
    CHECK(out_of<float>(f, "output") == out_of<float>(ref, "output"));
}
#endif
