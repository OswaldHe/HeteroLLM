// Defining a new memory processing pipeline with the development interface:
// cosine-similarity retrieval over a vector store, top-k, mean of the hits.
//
//   make examples && ./build/custom_mpp
#include <cmath>
#include <iostream>

#include "common.h"  // library helpers: TopKRetrieval, random_floats

using namespace heterollm;

// 1. Data types: same float matrices, different meanings.
struct Vectors : Memory<float> {};          // [N, D] stored vectors
struct UnitVectors : MemoryIndex<float> {   // [N, D] L2-normalized index
    void check_format() const override {
        if (shape().size() != 2) throw FormatError("UnitVectors must be [N, D]");
    }
};
struct QueryVec : InputQuery<float> {};      // [D]
struct Similarity : Score<float> {};         // [N]
struct Hits : RetIndex<int32_t> {};          // [k]
struct Centroid : Output<float> {};          // [D]

// 2. Stages: only the functional definition is mandatory; native kernels are
//    added later where the explorer recommends them.
struct Normalize : PrepareMem<Vectors, UnitVectors> {
    void run_ref_kernel(const Vectors& v, UnitVectors& u) override {
        const size_t N = v.dim(0), D = v.dim(1);
        u.resize({N, D});
        const float* x = v.data(here());  // data lives where the stage runs
        float* y = u.data(here());
        for (size_t n = 0; n < N; ++n) {
            float norm = 0;
            for (size_t d = 0; d < D; ++d) norm += x[n * D + d] * x[n * D + d];
            for (size_t d = 0; d < D; ++d) y[n * D + d] = x[n * D + d] / std::sqrt(norm);
        }
    }
};

struct Cosine : ComputeRel<UnitVectors, QueryVec, Similarity> {
    void run_ref_kernel(const UnitVectors& u, const QueryVec& q, Similarity& s) override {
        const size_t N = u.dim(0), D = u.dim(1);
        s.resize({N});
        const float* x = u.data(here());
        const float* y = q.data(here());
        float* out = s.data(here());
        for (size_t n = 0; n < N; ++n) {
            float acc = 0;
            for (size_t d = 0; d < D; ++d) acc += x[n * D + d] * y[d];
            out[n] = acc;
        }
    }
};

struct Mean : ApplyMem<Vectors, Hits, NoData, QueryVec, Centroid, RetMode::INDEX> {
    void run_ref_kernel(const Vectors& v, const Hits& h, const QueryVec&, Centroid& out) override {
        const size_t D = v.dim(1);
        out.resize({D});
        const float* x = v.data(here());
        const int32_t* ids = h.data(here());
        float* y = out.data(here());
        for (size_t d = 0; d < D; ++d) y[d] = 0;
        for (size_t i = 0; i < h.numel(); ++i)
            for (size_t d = 0; d < D; ++d) y[d] += x[ids[i] * D + d] / h.numel();
    }
};

int main() {
    // 3. Compose (types are checked at compile time) and place stages and data.
    auto pipe = compose_pipe(std::make_shared<Normalize>(), std::make_shared<Cosine>(),
                             std::make_shared<lib::TopKRetrieval<Similarity, Hits>>(4), std::make_shared<Mean>());
    pipe.get<Vectors>().assign(lib::random_floats(1000 * 64, 1), {1000, 64});
    pipe.get<QueryVec>().assign(lib::random_floats(64, 2), {64});

    Plan plan;
    plan.stages = {{"prepare_mem", Location::DENSE}, {"compute_rel", Location::DF}, {"retrieval", Location::DF},
                   {"apply_mem", Location::DENSE}};
    plan.data = {{"memory", Location::DENSE}, {"input_query", Location::DENSE}};
    for (auto& v : pipe.violations(pipe.complete(plan))) std::cout << "location check: " << v << "\n";
    pipe.apply_plan(pipe.insert_transfers(plan));  // add the move/copy ops the checker asked for
    std::cout << "plan: " << pipe.plan().to_json().dump() << "\n";

    // 4. Run (emulated devices here; native kernels and real handlers run the same code path).
    pipe.read_memory();
    auto stats = pipe.forward();
    std::cout << "hits:";
    for (int i : pipe.get<Hits>().to_vector()) std::cout << " " << i;
    std::cout << "\nstats: " << stats.to_json().dump() << "\n";
    return 0;
}
