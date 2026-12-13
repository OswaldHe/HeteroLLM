/**
 * @file stage.h
 * @brief Memory Processing Pipeline stages (Table II, Fig. 3).
 *
 * Every stage enforces its input/output data types at compile time and
 * exposes `execute(*)`, which
 *   1. checks that every input is resident on the stage's location,
 *   2. runs `check_format(*)` for data-dependent constraints,
 *   3. binds the outputs to the stage's location (outputs inherit the
 *      producer's placement),
 *   4. dispatches `run_dense_kernel` / `run_df_kernel` according to the
 *      location attribute (or the functional definition `run_ref_kernel` on the
 *      host and on emulated devices), and
 *   5. records latency and, when a perf Session is active, performance counts.
 */
#ifndef HETEROLLM_STAGE_H_
#define HETEROLLM_STAGE_H_

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <utility>
#include <vector>

#include "data.h"
#include "device.h"
#include "errors.h"
#include "location.h"
#include "perf.h"

namespace heterollm {

enum class StageKind : uint8_t { PREPARE_MEM, COMPUTE_REL, RETRIEVAL, APPLY_MEM, FUSED, CUSTOM };

inline const char* stage_kind_name(StageKind k) {
    switch (k) {
        case StageKind::PREPARE_MEM: return "prepare_mem";
        case StageKind::COMPUTE_REL: return "compute_rel";
        case StageKind::RETRIEVAL: return "retrieval";
        case StageKind::APPLY_MEM: return "apply_mem";
        case StageKind::FUSED: return "fused";
        case StageKind::CUSTOM: return "custom";
    }
    return "?";
}

/// Whether Retrieval passes indices (index) or the selected entries (memory) to ApplyMem.
enum class RetMode : uint8_t { INDEX, MEMORY };

/// How a stage executes on a location.
enum class KernelImpl : uint8_t { NONE, EMULATED, NATIVE };

struct SlotSpec {
    DataRole role;
    std::type_index type;
    std::string slot;       ///< slot name (role, or type name for custom roles)
    std::string type_name;  ///< semantic type name, e.g. "MemoryIndex" or "FP8Index"
};

template <typename... Ts> struct In {};
template <typename... Ts> struct Out {};

/// Base class of all stages; users may derive custom stages from it (through TypedStage).
class BaseStage {
public:
    explicit BaseStage(std::string name) : name_(std::move(name)) {}
    virtual ~BaseStage() = default;

    const std::string& name() const { return name_; }
    void set_name(std::string n) { name_ = std::move(n); }
    virtual StageKind kind() const = 0;
    /// Kinds of the original MPP stages this stage covers (several for fused stages).
    virtual std::vector<StageKind> covers() const { return {kind()}; }

    /// ST.set_device(dev): assign the stage to a location.
    void set_device(Location l) { device_ = l; }
    Location device() const { return device_; }

    /// How the stage runs on `l` with the installed handlers: HOST runs the
    /// functional definition; an emulated device runs it on that device's
    /// buffers; a real device needs a declared native kernel.
    KernelImpl impl(Location l) const {
        if (l == Location::HOST) return KernelImpl::NATIVE;
        if (UnifiedRuntime::get().handler(l).emulated()) return KernelImpl::EMULATED;
        return (native_ & loc_bit(l)) ? KernelImpl::NATIVE : KernelImpl::NONE;
    }
    bool has_native(Location l) const { return l == Location::HOST || (native_ & loc_bit(l)); }

    /// Fields of an input of type `t` that this stage reads (bit i = field i; all by
    /// default). The runtime moves only these fields to the stage's device, e.g. the
    /// projected query of an HMT segment but not the segment's embeddings.
    virtual uint64_t input_fields(const std::type_index& t) const {
        auto it = input_fields_.find(t);
        return it == input_fields_.end() ? ~uint64_t(0) : it->second;
    }
    virtual std::vector<SlotSpec> input_specs() const = 0;
    virtual std::vector<SlotSpec> output_specs() const = 0;
    /// Type-erased execution used by Pipeline; argument types are guaranteed by compose_pipe.
    virtual void execute_erased(const std::vector<DataBase*>& ins, const std::vector<DataBase*>& outs) = 0;
    /// Factories for default-constructed input/output objects (pipeline slot storage).
    virtual std::vector<std::shared_ptr<DataBase>> make_inputs() const = 0;
    virtual std::vector<std::shared_ptr<DataBase>> make_outputs() const = 0;

    double last_latency_us() const { return last_us_; }

protected:
    /// Declare which accelerator locations have native kernels (run_dense_kernel / run_df_kernel).
    void declare_native(std::initializer_list<Location> locs) {
        for (Location l : locs) native_ |= loc_bit(l);
    }
    /// Every kernel of this stage reads only the fields in `mask` of its input of type T.
    template <typename T> void declare_input_fields(uint64_t mask) { input_fields_[std::type_index(typeid(T))] = mask; }

    /// Location of the kernel invocation in progress (use it to access data: x.data(here())).
    Location here() const { return here_; }

    Location here_ = Location::HOST;
    double last_us_ = 0.0;

private:
    std::map<std::type_index, uint64_t> input_fields_;
    std::string name_;
    Location device_ = Location::HOST;
    uint8_t native_ = 0;
};

namespace detail {
template <typename D> SlotSpec spec_of() {
    D probe;
    return SlotSpec{D::kRole, std::type_index(typeid(D)), slot_key(probe), probe.type_name()};
}
template <typename D> DType default_precision_of() {
    if constexpr (std::is_same_v<typename D::value_type, void>) return DType::F32;
    else return dtype_of<typename D::value_type>();
}
}  // namespace detail

template <typename InList, typename OutList> class TypedStage;

template <typename... Ins, typename... Outs>
class TypedStage<In<Ins...>, Out<Outs...>> : public BaseStage {
    static_assert((is_data_v<Ins> && ...), "stage inputs must derive from heterollm::DataBase");
    static_assert((is_data_v<Outs> && ...), "stage outputs must derive from heterollm::DataBase");
    static_assert(sizeof...(Outs) >= 1, "a stage must produce at least one output");

public:
    using inputs = std::tuple<Ins...>;
    using outputs = std::tuple<Outs...>;
    using BaseStage::BaseStage;

    /// Per-stage runtime API.
    void execute(const Ins&... ins, Outs&... outs) {
        const Location loc = device();
        (require_resident_(ins, loc), ...);
        check_format(ins...);
        KernelImpl impl_kind = impl(loc);
        if (impl_kind == KernelImpl::NONE)
            throw NotImplementedError("stage '" + name() + "' has no kernel for " + to_string(loc) +
                                      " (implement run_" + (loc == Location::DF ? "df" : "dense") + "_kernel)");
        const std::vector<uint64_t> in_versions{ins.version()...};
        (outs.bind(loc), ...);

        perf::Session* ps = perf::session_ptr();
        struct CountGuard {
            perf::Session* s;
            ~CountGuard() { if (s) s->end_stage(); }
        } guard{ps};
        if (ps) ps->begin_stage(name(), first_precision_());
        here_ = loc;
        SimClock::take();
        auto t0 = std::chrono::steady_clock::now();
        if (impl_kind == KernelImpl::NATIVE && loc == Location::DENSE) run_dense_kernel(ins..., outs...);
        else if (impl_kind == KernelImpl::NATIVE && loc == Location::DF) run_df_kernel(ins..., outs...);
        else run_ref_kernel(ins..., outs...);
        UnifiedRuntime::get().handler(loc).synchronize();
        last_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        const auto sim = SimClock::take();  // simulated device time replaces the simulation's wall time
        if (sim.first > 0 && std::getenv("HETEROLLM_COSIM_VERBOSE"))
            std::fprintf(stderr, "stage %s: wall %.1f us, of which %.1f us simulation replaced by %.1f us\n", name().c_str(),
                         last_us_, sim.first, sim.second);
        last_us_ = last_us_ - sim.first + sim.second;
        // The same input versions on the same device and kernel as the previous run: the
        // (deterministic) outputs are bitwise the same, so consumers keep cached device layouts.
        if (sizeof...(Ins) > 0 && in_versions == last_in_versions_ && loc == last_loc_ && impl_kind == last_impl_)
            (outs.set_changed_from(DataBase::kUnchanged), ...);
        last_in_versions_ = in_versions;
        last_loc_ = loc;
        last_impl_ = impl_kind;
        if (ps) {
            (record_traffic_(*ps, ins, true), ...);
            (record_traffic_(*ps, outs, false), ...);
        }
    }

    /// Data-dependent input validation; the default runs each input's check_format().
    virtual void check_format(const Ins&... ins) const { (ins.check_format(), ...); }

    std::vector<SlotSpec> input_specs() const override { return {detail::spec_of<Ins>()...}; }
    std::vector<SlotSpec> output_specs() const override { return {detail::spec_of<Outs>()...}; }
    std::vector<std::shared_ptr<DataBase>> make_inputs() const override { return {std::make_shared<Ins>()...}; }
    std::vector<std::shared_ptr<DataBase>> make_outputs() const override { return {std::make_shared<Outs>()...}; }
    void execute_erased(const std::vector<DataBase*>& ins, const std::vector<DataBase*>& outs) override {
        erased_(ins, outs, std::index_sequence_for<Ins...>{}, std::index_sequence_for<Outs...>{});
    }

protected:
    /// Functional definition (host reference). Mandatory: it defines the
    /// stage's semantics, drives performance counting and backs emulation.
    virtual void run_ref_kernel(const Ins&... ins, Outs&... outs) = 0;
    virtual void run_dense_kernel(const Ins&..., Outs&...) {
        throw NotImplementedError("stage '" + name() + "' declares no dense kernel");
    }
    virtual void run_df_kernel(const Ins&..., Outs&...) {
        throw NotImplementedError("stage '" + name() + "' declares no dataflow kernel");
    }

private:
    std::vector<uint64_t> last_in_versions_;  // inputs, device and kernel of the previous run
    Location last_loc_ = Location::HOST;
    KernelImpl last_impl_ = KernelImpl::NONE;

    template <typename D> void require_resident_(const D& d, Location loc) const {
        if (!d.resident_on(loc))
            throw LocationError("stage '" + name() + "' on " + to_string(loc) + " consumes " + d.type_name() +
                                " resident on " + to_string(d.residency()) + "; move or copy it first");
    }
    template <typename D> static void record_traffic_(perf::Session& ps, const D& d, bool read) {
        auto& c = *ps.current();
        auto key = slot_key(d);
        auto& t = c.offchip[key];
        t.dtype = d.num_fields() ? dtype_name(d.field(0).dtype) : "f32";
        if (read) {
            auto it = c.read_override.find(key);
            t.read += it != c.read_override.end() ? it->second : d.bytes();
        } else {
            t.write += d.bytes();
        }
    }
    static DType first_precision_() {
        using First = std::tuple_element_t<0, std::tuple<Ins..., Outs...>>;
        return detail::default_precision_of<First>();
    }
    template <size_t... I, size_t... O>
    void erased_(const std::vector<DataBase*>& ins, const std::vector<DataBase*>& outs, std::index_sequence<I...>,
                 std::index_sequence<O...>) {
        execute(static_cast<const Ins&>(*ins.at(I))..., static_cast<Outs&>(*outs.at(O))...);
    }
};

// ---------------------------------------------------------------------------
// The four MPP stage classes
// ---------------------------------------------------------------------------

namespace detail {
template <typename D> constexpr bool role_is(DataRole r) { return D::kRole == r; }
}  // namespace detail

/// Prepare Memory: generate a memory index from memory for fast search.
template <typename MemoryT, typename MemoryIndexT>
class PrepareMem : public TypedStage<In<MemoryT>, Out<MemoryIndexT>> {
    static_assert(detail::role_is<MemoryT>(DataRole::MEMORY), "PrepareMem input must be a Memory type");
    static_assert(detail::role_is<MemoryIndexT>(DataRole::MEMORY_INDEX), "PrepareMem output must be a MemoryIndex type");

public:
    explicit PrepareMem(std::string name = "prepare_mem") : TypedStage<In<MemoryT>, Out<MemoryIndexT>>(std::move(name)) {}
    StageKind kind() const override { return StageKind::PREPARE_MEM; }
};

/// Compute Relevancy: score input queries against memory entries.
template <typename MemoryIndexT, typename InputQueryT, typename ScoreT>
class ComputeRel : public TypedStage<In<MemoryIndexT, InputQueryT>, Out<ScoreT>> {
    static_assert(detail::role_is<MemoryIndexT>(DataRole::MEMORY_INDEX), "ComputeRel input #1 must be a MemoryIndex type");
    static_assert(detail::role_is<InputQueryT>(DataRole::INPUT_QUERY), "ComputeRel input #2 must be an InputQuery type");
    static_assert(detail::role_is<ScoreT>(DataRole::SCORE), "ComputeRel output must be a Score type");

public:
    explicit ComputeRel(std::string name = "compute_rel")
        : TypedStage<In<MemoryIndexT, InputQueryT>, Out<ScoreT>>(std::move(name)) {}
    StageKind kind() const override { return StageKind::COMPUTE_REL; }
};

namespace detail {
template <typename ScoreT, typename MemoryT, typename RetIndexT, typename RetMemoryT, RetMode M>
struct RetrievalSig {
    using in = std::conditional_t<M == RetMode::INDEX, In<ScoreT>, In<ScoreT, MemoryT>>;
    using out = std::conditional_t<M == RetMode::INDEX, Out<RetIndexT>, Out<RetMemoryT>>;
};
template <typename MemoryT, typename RetIndexT, typename RetMemoryT, typename InputQueryT, typename OutputT, RetMode M>
struct ApplySig {
    using in = std::conditional_t<M == RetMode::INDEX, In<MemoryT, RetIndexT, InputQueryT>, In<RetMemoryT, InputQueryT>>;
    using out = Out<OutputT>;
};
}  // namespace detail

/// Retrieval: extract relevant memory entries (mode=memory) or their indices (mode=index).
template <typename ScoreT, typename MemoryT, typename RetIndexT, typename RetMemoryT, RetMode M>
class Retrieval : public TypedStage<typename detail::RetrievalSig<ScoreT, MemoryT, RetIndexT, RetMemoryT, M>::in,
                                    typename detail::RetrievalSig<ScoreT, MemoryT, RetIndexT, RetMemoryT, M>::out> {
    using Base = TypedStage<typename detail::RetrievalSig<ScoreT, MemoryT, RetIndexT, RetMemoryT, M>::in,
                            typename detail::RetrievalSig<ScoreT, MemoryT, RetIndexT, RetMemoryT, M>::out>;
    static_assert(detail::role_is<ScoreT>(DataRole::SCORE), "Retrieval input must be a Score type");
    static_assert(M != RetMode::INDEX || detail::role_is<RetIndexT>(DataRole::RET_INDEX),
                  "Retrieval(mode=index) must output a RetIndex type");
    static_assert(M != RetMode::MEMORY || (detail::role_is<RetMemoryT>(DataRole::RET_MEMORY) &&
                                           detail::role_is<MemoryT>(DataRole::MEMORY)),
                  "Retrieval(mode=memory) must read a Memory type and output a RetMemory type");

public:
    static constexpr RetMode mode = M;
    explicit Retrieval(std::string name = "retrieval") : Base(std::move(name)) {}
    StageKind kind() const override { return StageKind::RETRIEVAL; }
};

/// Apply to Inference: compute the output from retrieved memory (mode=memory) or indices (mode=index).
template <typename MemoryT, typename RetIndexT, typename RetMemoryT, typename InputQueryT, typename OutputT, RetMode M>
class ApplyMem : public TypedStage<typename detail::ApplySig<MemoryT, RetIndexT, RetMemoryT, InputQueryT, OutputT, M>::in,
                                   typename detail::ApplySig<MemoryT, RetIndexT, RetMemoryT, InputQueryT, OutputT, M>::out> {
    using Base = TypedStage<typename detail::ApplySig<MemoryT, RetIndexT, RetMemoryT, InputQueryT, OutputT, M>::in,
                            typename detail::ApplySig<MemoryT, RetIndexT, RetMemoryT, InputQueryT, OutputT, M>::out>;
    static_assert(detail::role_is<InputQueryT>(DataRole::INPUT_QUERY), "ApplyMem query must be an InputQuery type");
    static_assert(detail::role_is<OutputT>(DataRole::OUTPUT), "ApplyMem output must be an Output type");
    static_assert(M != RetMode::INDEX || (detail::role_is<MemoryT>(DataRole::MEMORY) &&
                                          detail::role_is<RetIndexT>(DataRole::RET_INDEX)),
                  "ApplyMem(mode=index) reads Memory and RetIndex types");
    static_assert(M != RetMode::MEMORY || detail::role_is<RetMemoryT>(DataRole::RET_MEMORY),
                  "ApplyMem(mode=memory) reads a RetMemory type");

public:
    static constexpr RetMode mode = M;
    explicit ApplyMem(std::string name = "apply_mem") : Base(std::move(name)) {}
    StageKind kind() const override { return StageKind::APPLY_MEM; }
};

/// Custom stage with arbitrary typed inputs/outputs, used to connect MPPs or
/// express computations that do not map onto an MPP stage.
template <typename InList, typename OutList>
class CustomStage : public TypedStage<InList, OutList> {
public:
    explicit CustomStage(std::string name) : TypedStage<InList, OutList>(std::move(name)) {}
    StageKind kind() const override { return StageKind::CUSTOM; }
};

}  // namespace heterollm

#endif  // HETEROLLM_STAGE_H_
