// Native BM25 kernels against the functional definitions: HIP scoring on a
// real GPU (HIP=1) and both U55C kernels through TAPA (TAPA=1; software
// simulation unless HETEROLLM_BM25_BITSTREAM / HETEROLLM_BM25_MANUAL_BITSTREAM).
#include <cstdlib>

#include "doctest.h"
#include "heterollm/runtime/devices.h"
#include "rag.h"

using namespace heterollm;
using namespace heterollm::lib;

namespace {

struct DeviceGuard {
    ~DeviceGuard() { UnifiedRuntime::get().reset(); }
};

Pipeline run(runtime::Params p, const Plan* plan) {
    auto& e = runtime::Registry::get().at("bm25_rag");
    Pipeline pipe = e.make(p);
    e.example_inputs(pipe, {{"num_docs", 3000}}, 5, p);
    if (plan) pipe.apply_plan(pipe.insert_transfers(*plan));
    pipe.read_memory();
    pipe.forward();
    return pipe;
}

}  // namespace

TEST_CASE("hw: HIP BM25-RAG (index, scoring, top-k, prompt) is bit-identical to the functional definition") {
    if (!hip::available()) {
        MESSAGE("no HIP GPU visible: skipped");
        return;
    }
    runtime::register_library();
    for (std::string variant : {"precomputed", "manual"}) {
        CAPTURE(variant);
        DeviceGuard guard;
        runtime::Params p;
        p.num = {{"top_k", 16}};
        p.str = {{"variant", variant}};
        Pipeline ref = run(p, nullptr);
        hip::install(0);
        Plan plan = ref.uniform_plan(Location::DENSE);
        Pipeline g = run(p, &plan);
        for (auto& st : g.stages()) CHECK(st->impl(Location::DENSE) == KernelImpl::NATIVE);
        auto& gi = g.get<rag::BM25Index>();
        auto& ri = ref.get<rag::BM25Index>();
        for (size_t f = 0; f < ri.num_fields(); ++f) {
            CAPTURE(f);
            std::vector<uint8_t> a(gi.field(f).bytes()), b(ri.field(f).bytes());
            gi.read_field_to_host(f, a.data());
            ri.read_field_to_host(f, b.data());
            CHECK(a == b);
        }
        CHECK(g.get<rag::DocScore>().to_vector() == ref.get<rag::DocScore>().to_vector());
        CHECK(g.get<rag::DocIds>().to_vector() == ref.get<rag::DocIds>().to_vector());
        CHECK(g.get<rag::Prompt>().to_vector() == ref.get<rag::Prompt>().to_vector());
    }
}

TEST_CASE("hw: HIP 2-stage RAG (BM25 + cross-encoder reranker) matches the functional definition") {
    if (!hip::available()) {
        MESSAGE("no HIP GPU visible: skipped");
        return;
    }
    runtime::register_library();
    DeviceGuard guard;
    auto& e = runtime::Registry::get().at("bm25_rerank");
    runtime::Params p;  // 32 candidates of up to 128 tokens, keep 4
    auto build = [&](const Plan* plan) {
        Pipeline pipe = e.make(p);
        e.example_inputs(pipe, {{"num_docs", 3000}}, 5, p);
        if (plan) pipe.apply_plan(pipe.insert_transfers(*plan));
        pipe.read_memory();
        pipe.forward();
        return pipe;
    };
    Pipeline ref = build(nullptr);
    hip::install(0);
    Plan plan = ref.uniform_plan(Location::DENSE);
    Pipeline g = build(&plan);
    for (auto& st : g.stages()) CHECK(st->impl(Location::DENSE) == KernelImpl::NATIVE);
    CHECK(g.get<rag::DocIds>().to_vector() == ref.get<rag::DocIds>().to_vector());
    CHECK(g.get<rag::Prompt>().to_vector() == ref.get<rag::Prompt>().to_vector());  // same reranked order
}

#ifdef HETEROLLM_WITH_TAPA
TEST_CASE("hw: U55C BM25 kernels (precomputed TF-IDF and manual) match their functional definitions") {
    runtime::register_library();
    for (std::string variant : {"precomputed", "manual"}) {
        CAPTURE(variant);
        DeviceGuard guard;
        runtime::Params p;
        p.num = {{"top_k", 16}};
        p.str = {{"variant", variant}};
        Pipeline ref = run(p, nullptr);
        const char* bit = std::getenv(variant == "manual" ? "HETEROLLM_BM25_MANUAL_BITSTREAM" : "HETEROLLM_BM25_BITSTREAM");
        tapa_df::install("u55c", bit ? bit : "");
        p.str["indexer"] = "fpga";
        Plan plan = ref.uniform_plan(Location::HOST);
        plan.stages.erase("compute_rel");
        plan.stages.erase("retrieval");
        plan.stages["compute_rel+retrieval"] = Location::DF;
        Pipeline f = run(p, &plan);
        CHECK(f.stages()[1]->impl(Location::DF) == KernelImpl::NATIVE);
        CHECK(f.get<rag::DocIds>().to_vector() == ref.get<rag::DocIds>().to_vector());
        CHECK(f.get<rag::Prompt>().to_vector() == ref.get<rag::Prompt>().to_vector());
    }
}
#endif
