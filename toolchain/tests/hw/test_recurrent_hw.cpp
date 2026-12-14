// Native HMT / Engram kernels against the functional definitions: HIP kernels
// (HIP=1), the U55C DeepSeek Engram kernel through TAPA (TAPA=1; csim unless
// HETEROLLM_ENGRAM_BITSTREAM is set), and the GPU-FPGA plan of the paper.
#include <cstdlib>
#include <string>

#include "doctest.h"
#include "heterollm/runtime/devices.h"
#include "recurrent.h"

using namespace heterollm;
using namespace heterollm::lib;

namespace {

struct DeviceGuard {
    ~DeviceGuard() { UnifiedRuntime::get().reset(); }
};

Pipeline run(const std::string& name, const runtime::Params& p, const runtime::Env& env, const Plan* plan) {
    auto& e = runtime::Registry::get().at(name);
    Pipeline pipe = e.make(p);
    e.example_inputs(pipe, env, 5, p);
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

void check_close(const std::vector<float>& a, const std::vector<float>& b, double eps = 1e-3) {
    REQUIRE(a.size() == b.size());
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += !(a[i] == doctest::Approx(b[i]).epsilon(eps).scale(1.0));
    CHECK(bad == 0);
}

runtime::Params deepseek(bool kernel_tables) {
    runtime::Params p;
    p.str = {{"variant", "deepseek"}};
    if (!kernel_tables) p.num = {{"heads_per_ngram", 4}, {"embed_dim", 32}, {"groups", 2}, {"d_model", 256}, {"rows_per_head", 4093}};
    return p;
}

}  // namespace

TEST_CASE("hw: HIP kernels of HMT and Engram (generic, deepseek) match the functional definitions") {
    if (!hip::available()) {
        MESSAGE("no HIP GPU visible: skipped");
        return;
    }
    runtime::register_library();
    struct Case {
        std::string name;
        runtime::Params p;
        runtime::Env env;
    };
    std::vector<Case> cases = {{"hmt", {}, {{"num_memories", 4096}}},
                               {"engram", {}, {{"tokens", 256}}},
                               {"engram", deepseek(false), {{"tokens", 61}}}};
    for (auto& c : cases) {
        CAPTURE(c.name);
        CAPTURE(c.p.gets("variant", "generic"));
        DeviceGuard guard;
        Pipeline ref = run(c.name, c.p, c.env, nullptr);
        hip::install(0);
        Plan dense = ref.uniform_plan(Location::DENSE);
        Pipeline g = run(c.name, c.p, c.env, &dense);
        for (auto& s : g.stages()) CHECK(s->impl(Location::DENSE) == KernelImpl::NATIVE);
        if (c.name == "engram") {
            CHECK(out_of<int64_t>(g, "score") == out_of<int64_t>(ref, "score"));  // table rows
            if (c.p.gets("variant", "") == "deepseek")
                CHECK(out_of<float>(g, "ret_memory") == out_of<float>(ref, "ret_memory"));  // exact int projection
        }
        check_close(out_of<float>(g, "output"), out_of<float>(ref, "output"));
    }
}

#ifdef HETEROLLM_WITH_TAPA
TEST_CASE("hw: the U55C HMT recall kernel (cross attention + soft recall) matches the functional definition") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_HMT_BITSTREAM");
    runtime::Params p;
    p.num = {{"d_model", 4096}, {"d_key", 128}, {"segment_len", 4}};
    // RTL co-simulation of the float datapath (DSP primitive models) runs at tens of
    // cycles per second: a small bank there; the structure does not depend on N.
    const bool rtl = bit && std::string(bit).size() > 3 && std::string(bit).substr(std::string(bit).size() - 3) == ".xo";
    const runtime::Env env = {{"num_memories", rtl ? 64 : 1000}};
    Pipeline ref = run("hmt", p, env, nullptr);
    tapa_df::install("u55c", bit ? bit : "");
    p.str["indexer"] = "fpga";
    Plan plan = ref.uniform_plan(Location::HOST);
    plan.stages.erase("compute_rel");
    plan.stages.erase("retrieval");
    plan.stages["compute_rel+retrieval"] = Location::DF;
    Pipeline f = run("hmt", p, env, &plan);
    CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
    check_close(out_of<float>(f, "ret_memory"), out_of<float>(ref, "ret_memory"), 1e-4);
    check_close(out_of<float>(f, "output"), out_of<float>(ref, "output"), 1e-4);
}

TEST_CASE("hw: the U55C DeepSeek Engram kernel (hash + gather + int16 projection) matches the functional definition") {
    runtime::register_library();
    const char* bit = std::getenv("HETEROLLM_ENGRAM_BITSTREAM");
    auto p = deepseek(true);  // the kernel's 16 x 646k-row tables (1.3 GB) and [5120 x 1024] projection
    const runtime::Params p0 = p;
    const runtime::Env env = {{"tokens", 7}};  // odd: the wrapper pads one token
    Pipeline ref = run("engram", p, env, nullptr);
    for (bool gpu : {false, true}) {
        CAPTURE(gpu);
        if (gpu && !hip::available()) {
            MESSAGE("no HIP GPU visible: GPU-FPGA plan skipped");
            continue;
        }
        DeviceGuard guard;
        tapa_df::install("u55c", bit ? bit : "");
        if (gpu) hip::install(0);
        p.str["indexer"] = "fpga";
        Plan plan = ref.uniform_plan(Location::HOST);
        plan.stages.erase("compute_rel");
        plan.stages.erase("retrieval");
        plan.stages["compute_rel+retrieval"] = Location::DF;
        if (gpu) {  // the paper's GPU-FPGA mapping: the window lives on the GPU, DF gets a copy
            plan.stages["apply_mem"] = Location::DENSE;
            plan.data["input_query"] = Location::DENSE;
        }
        Pipeline f = run("engram", p, env, &plan);
        CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
        CHECK(out_of<float>(f, "ret_memory") == out_of<float>(ref, "ret_memory"));
        if (gpu)
            check_close(out_of<float>(f, "output"), out_of<float>(ref, "output"));
        else
            CHECK(out_of<float>(f, "output") == out_of<float>(ref, "output"));
        // A second call of the stage with other tokens and tables: on the board the projection
        // is still on chip (no weight load), and a kernel that stops after its first call fails.
        auto& e = runtime::Registry::get().at("engram");
        const runtime::Env env2 = {{"tokens", 5}};
        Pipeline ref2 = e.make(p0);
        e.example_inputs(ref2, env2, 6, p0);
        ref2.read_memory();
        ref2.forward();
        e.example_inputs(f, env2, 6, p);
        f.apply_plan(f.insert_transfers(plan));
        f.read_memory();
        f.forward();
        CHECK(out_of<float>(f, "ret_memory") == out_of<float>(ref2, "ret_memory"));
    }
}
#endif
