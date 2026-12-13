// Native DSA kernels against the functional definition: HIP kernels on a real
// GPU (HIP=1) and the U55C indexer through TAPA (TAPA=1; software simulation
// unless HETEROLLM_BITSTREAM points at indexer_top's xclbin).
#include <algorithm>
#include <cstdlib>
#include <set>
#include <string>

#include "doctest.h"
#include "dsa.h"
#include "heterollm/runtime/devices.h"

using namespace heterollm;
using namespace heterollm::lib;

namespace {

struct DeviceGuard {  // restore emulated devices for the other tests
    ~DeviceGuard() { UnifiedRuntime::get().reset(); }
};

runtime::Params dsa_params(const std::string& indexer) {
    runtime::Params p;
    p.num = {{"d_latent", 512}, {"d_index", 128}, {"index_heads", 16}, {"heads", 4}, {"top_k", 2048}};
    p.str = {{"indexer", indexer}};
    return p;
}

Pipeline run(const runtime::Params& p, const runtime::Env& env, const Plan* plan) {
    auto& e = runtime::Registry::get().at("dsa");
    Pipeline pipe = e.make(p);
    e.example_inputs(pipe, env, 11, p);
    if (plan) pipe.apply_plan(pipe.insert_transfers(*plan));
    pipe.read_memory();
    pipe.forward();
    return pipe;
}

double overlap(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::set<int32_t> sa(a.begin(), a.end());
    size_t hit = 0;
    for (int32_t x : b) hit += sa.count(x);
    return double(hit) / double(b.size());
}

void check_close(const std::vector<float>& a, const std::vector<float>& b, double tol) {
    REQUIRE(a.size() == b.size());
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(double(a[i]) - b[i]) / (1e-3 + std::abs(double(b[i]))));
    CHECK(worst < tol);
}

}  // namespace

TEST_CASE("hw: native HIP kernels of DSA match the functional definition") {
    if (!hip::available()) {
        MESSAGE("no HIP GPU visible: skipped");
        return;
    }
    runtime::register_library();
    DeviceGuard guard;
    runtime::Env env{{"seq_len", 8192}, {"batch", 2}};
    auto p = dsa_params("separate");
    p.num["index_heads"] = 64;  // the GPU kernels are not tied to the FPGA's 16 heads
    Pipeline ref = run(p, env, nullptr);

    hip::install(0);
    Pipeline gpu = runtime::Registry::get().at("dsa").make(p);
    REQUIRE(gpu.stages()[1]->impl(Location::DENSE) == KernelImpl::NATIVE);
    Plan dense = gpu.uniform_plan(Location::DENSE);
    Pipeline g = run(p, env, &dense);

    auto k_ref = ref.get<dsa::KeyIndex>().to_vector(), k_gpu = g.get<dsa::KeyIndex>().to_vector();
    size_t off_by_more = 0;
    for (size_t i = 0; i < k_ref.size(); ++i) off_by_more += std::abs(int(k_ref[i]) - int(k_gpu[i])) > 1;
    CHECK(off_by_more == 0);  // RoPE in float on both sides: at most one int16 step apart
    auto ids_ref = ref.get<dsa::TopKIds>().to_vector(), ids_gpu = g.get<dsa::TopKIds>().to_vector();
    CHECK(overlap(ids_ref, ids_gpu) > 0.99);
    // With identical selections the attention outputs agree up to float reassociation.
    if (ids_ref == ids_gpu) check_close(g.get<dsa::AttnOut>().to_vector(), ref.get<dsa::AttnOut>().to_vector(), 1e-3);

    // Indexer + top-k on the GPU from the reference key index (exact integer scores).
    Pipeline h = runtime::Registry::get().at("dsa").make(p);
    runtime::Registry::get().at("dsa").example_inputs(h, env, 11, p);
    Plan mixed = h.uniform_plan(Location::HOST);
    mixed.stages["compute_rel"] = mixed.stages["retrieval"] = Location::DENSE;
    h.apply_plan(h.insert_transfers(mixed));
    h.read_memory();
    h.forward();
    CHECK(h.get<dsa::TopKIds>().to_vector() == ids_ref);
    check_close(h.get<dsa::AttnOut>().to_vector(), ref.get<dsa::AttnOut>().to_vector(), 1e-5);
}

#ifdef HETEROLLM_WITH_TAPA
TEST_CASE("hw: the U55C 64-head indexer (indexer_hl) selects exactly the functional definition's top-k") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_DSA_HL_BITSTREAM");
    // Not a multiple of the 6 key channels or the 32 top-k lanes (padding keys, a partial
    // last line). Under RTL co-simulation: the smallest such length a top-2048 needs.
    const bool rtl = bit && std::string(bit).size() > 3 && std::string(bit).substr(std::string(bit).size() - 3) == ".xo";
    runtime::Env env{{"seq_len", rtl ? 2051 : 8191}, {"batch", 1}};
    auto p = dsa_params("separate");
    p.num["index_heads"] = 64;
    Pipeline ref = run(p, env, nullptr);
    tapa_df::install("u55c", bit ? bit : "");
    p.str["indexer"] = "fpga";
    Plan plan = ref.uniform_plan(Location::HOST);
    plan.stages.erase("compute_rel");
    plan.stages.erase("retrieval");
    plan.stages["compute_rel+retrieval"] = Location::DF;
    Pipeline f = run(p, env, &plan);
    CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
    auto a = ref.get<dsa::TopKIds>().to_vector(), b = f.get<dsa::TopKIds>().to_vector();
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    CHECK(a == b);  // the same set; the kernel emits it in token order
    check_close(f.get<dsa::AttnOut>().to_vector(), ref.get<dsa::AttnOut>().to_vector(), 1e-4);
}

TEST_CASE("hw: the U55C int8 indexer (indexer_hl8) selects exactly the int8 definition's top-k") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_DSA_HL8_BITSTREAM");
    const bool rtl = bit && std::string(bit).size() > 3 && std::string(bit).substr(std::string(bit).size() - 3) == ".xo";
    // padding keys, a partial last line; HETEROLLM_DSA_TEST_LEN overrides (e.g. the board's length in RTL cosim)
    const char* len = std::getenv("HETEROLLM_DSA_TEST_LEN");
    runtime::Env env{{"seq_len", len ? std::atoi(len) : rtl ? 2051 : 8191}, {"batch", 1}};
    auto p = dsa_params("separate");
    p.num["index_heads"] = 64;
    p.str["precision"] = "int8";
    Pipeline ref = run(p, env, nullptr);
    tapa_df::install("u55c", bit ? bit : "");
    p.str["indexer"] = "fpga";
    Plan plan = ref.uniform_plan(Location::HOST);
    plan.stages.erase("compute_rel");
    plan.stages.erase("retrieval");
    plan.stages["compute_rel+retrieval"] = Location::DF;
    Pipeline f = run(p, env, &plan);
    CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
    auto a = ref.get<dsa::TopKIds>().to_vector(), b = f.get<dsa::TopKIds>().to_vector();
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    CHECK(a == b);
    check_close(f.get<dsa::AttnOut>().to_vector(), ref.get<dsa::AttnOut>().to_vector(), 1e-4);
}

TEST_CASE("hw: the U55C indexer (fused ComputeRel+Retrieval on DF) matches the functional definition") {
    runtime::register_library();
    DeviceGuard guard;
    const char* bit = std::getenv("HETEROLLM_BITSTREAM");
    runtime::Env env{{"seq_len", 2048}, {"batch", 1}};
    auto p = dsa_params("fpga");
    Pipeline ref = run(dsa_params("separate"), env, nullptr);

    tapa_df::install("u55c", bit ? bit : "");
    Plan plan = ref.uniform_plan(Location::HOST);
    plan.stages.erase("compute_rel");
    plan.stages.erase("retrieval");
    plan.stages["compute_rel+retrieval"] = Location::DF;
    if (hip::available()) {  // the paper's mapping: dense / DF / dense
        hip::install(0);
        plan.stages["prepare_mem"] = plan.stages["apply_mem"] = Location::DENSE;
        plan.data = {{"memory", Location::DENSE}, {"input_query", Location::DENSE}};
    }
    Pipeline f = run(p, env, &plan);
    CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
    CHECK(overlap(ref.get<dsa::TopKIds>().to_vector(), f.get<dsa::TopKIds>().to_vector()) > 0.99);
}
#endif
