/**
 * @file perf.h
 * @brief Performance Counter API (Fig. 1, Section V-A).
 *
 * While a counting Session is active, every stage execution records
 *  - off-chip traffic of its inputs and outputs (automatic: inputs and outputs
 *    are assumed to reside in off-chip memory), and
 *  - arithmetic operations grouped by precision, either injected
 *    automatically into the functional definition by tools/inject_counters.py
 *    or annotated by the developer with the HL_PERF_* macros below.
 * Developers refine the automatic estimate by annotating operation counts,
 * precision, memory traffic (e.g. sparse reads) and on-chip traffic.
 */
#ifndef HETEROLLM_PERF_H_
#define HETEROLLM_PERF_H_

#include <cstdint>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "data.h"

namespace heterollm {
namespace perf {

enum class Op : uint8_t { ADD, MUL, MAC, DIV, EXP, LOG, SQRT, CMP, OTHER };

inline const char* op_name(Op o) {
    switch (o) {
        case Op::ADD: return "add"; case Op::MUL: return "mul"; case Op::MAC: return "mac";
        case Op::DIV: return "div"; case Op::EXP: return "exp"; case Op::LOG: return "log";
        case Op::SQRT: return "sqrt"; case Op::CMP: return "cmp"; case Op::OTHER: return "other";
    }
    return "?";
}

/// Element type -> precision class; unsupported types (bool, size_t loop
/// counters...) fall back to `fallback`.
template <typename T>
constexpr DType precision_or(DType fallback) {
    using U = std::remove_cv_t<std::remove_reference_t<T>>;
    if constexpr (dtype_traits<U>::supported) return dtype_traits<U>::value;
    else if constexpr (std::is_same_v<U, size_t>) return DType::U64;
    else return fallback;
}

struct SlotTraffic {
    std::string dtype;
    uint64_t read = 0;
    uint64_t write = 0;
};

struct StageCounts {
    std::map<std::string, uint64_t> ops;          ///< "<dtype>.<op>" -> count
    std::map<std::string, SlotTraffic> offchip;   ///< slot -> bytes read / written
    std::map<std::string, uint64_t> sram;         ///< "<dtype>" -> on-chip bytes
    std::map<std::string, uint64_t> read_override;  ///< slot -> annotated bytes actually read
    uint64_t calls = 0;
};

class Session {
public:
    std::map<std::string, StageCounts> stages;

    /// Stages may nest (a fused stage executes its sub-stages); counts go to the innermost.
    void begin_stage(const std::string& name, DType default_precision) {
        stack_.push_back({&stages[name], default_precision});
        stack_.back().counts->calls++;
        current_ = stack_.back().counts;
        default_ = default_precision;
    }
    void end_stage() {
        stack_.pop_back();
        current_ = stack_.empty() ? nullptr : stack_.back().counts;
        default_ = stack_.empty() ? DType::F32 : stack_.back().precision;
    }
    StageCounts* current() { return current_; }
    DType default_precision() const { return default_; }

    void record_op(Op op, DType p, uint64_t n) {
        if (current_) current_->ops[std::string(dtype_name(p)) + "." + op_name(op)] += n;
    }
    void record_sram(DType p, uint64_t bytes) {
        if (current_) current_->sram[dtype_name(p)] += bytes;
    }
    void override_read(const std::string& slot, uint64_t bytes) {
        if (current_) current_->read_override[slot] += bytes;
    }
    /// Off-chip traffic of a buffer that is not a pipeline slot (e.g. weights).
    void record_offchip(const std::string& name, DType p, uint64_t bytes) {
        if (!current_) return;
        auto& t = current_->offchip[name];
        t.dtype = dtype_name(p);
        t.read += bytes;
    }

private:
    struct Frame { StageCounts* counts; DType precision; };
    std::vector<Frame> stack_;
    StageCounts* current_ = nullptr;
    DType default_ = DType::F32;
};

inline Session*& session_ptr() {
    static thread_local Session* s = nullptr;
    return s;
}
inline bool active() { return session_ptr() != nullptr && session_ptr()->current() != nullptr; }

/// RAII: enable counting for the current thread.
class Scope {
public:
    explicit Scope(Session& s) : prev_(session_ptr()) { session_ptr() = &s; }
    ~Scope() { session_ptr() = prev_; }

private:
    Session* prev_;
};

inline void record_op(Op op, DType p, uint64_t n) {
    if (active()) session_ptr()->record_op(op, p, n);
}
inline DType default_precision() { return active() ? session_ptr()->default_precision() : DType::F32; }
/// Used by injected code inside conditions: `if ((perf::tick(Op::CMP, 1), cond))`.
inline void tick(Op op, uint64_t n) {
    if (active()) session_ptr()->record_op(op, session_ptr()->default_precision(), n);
}

}  // namespace perf
}  // namespace heterollm

// ---- annotation / injection macros ----------------------------------------

/// Count `n` operations `op` (ADD, MUL, MAC, DIV, EXP, LOG, SQRT, CMP, OTHER)
/// at the precision of C++ type T.
#define HL_PERF_OPS(op, T, n)                                                                              \
    do {                                                                                                   \
        if (::heterollm::perf::active())                                                                   \
            ::heterollm::perf::record_op(::heterollm::perf::Op::op,                                        \
                                         ::heterollm::perf::precision_or<T>(::heterollm::perf::default_precision()), \
                                         static_cast<uint64_t>(n));                                        \
    } while (0)

/// Count `n` operations at the stage's default precision (its first input's element type).
#define HL_PERF_OPS_DEFAULT(op, n) \
    ::heterollm::perf::record_op(::heterollm::perf::Op::op, ::heterollm::perf::default_precision(), static_cast<uint64_t>(n))

/// Annotate on-chip (intermediate) traffic in bytes at the precision of type T.
#define HL_PERF_SRAM_BYTES(T, bytes)                                                                       \
    do {                                                                                                   \
        if (::heterollm::perf::active())                                                                   \
            ::heterollm::perf::session_ptr()->record_sram(                                                 \
                ::heterollm::perf::precision_or<T>(::heterollm::perf::default_precision()),                \
                static_cast<uint64_t>(bytes));                                                             \
    } while (0)

/// Replace the automatic off-chip read volume of an input (e.g. a sparse
/// gather that touches only the selected rows of a large Memory).
#define HL_PERF_READ_BYTES(data_obj, bytes)                                                                \
    do {                                                                                                   \
        if (::heterollm::perf::active())                                                                   \
            ::heterollm::perf::session_ptr()->override_read(::heterollm::slot_key(data_obj),                  \
                                                            static_cast<uint64_t>(bytes));                 \
    } while (0)

/// Off-chip traffic of a non-slot buffer such as stage weights (shared across a batch).
#define HL_PERF_OFFCHIP_BYTES(name, T, bytes)                                                              \
    do {                                                                                                   \
        if (::heterollm::perf::active())                                                                   \
            ::heterollm::perf::session_ptr()->record_offchip(                                              \
                name, ::heterollm::perf::precision_or<T>(::heterollm::perf::default_precision()),          \
                static_cast<uint64_t>(bytes));                                                             \
    } while (0)

#endif  // HETEROLLM_PERF_H_
