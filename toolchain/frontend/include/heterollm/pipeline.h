/**
 * @file pipeline.h
 * @brief compose_pipe, deployment plans and location checking (Fig. 3, Fig. 5).
 *
 * compose_pipe(stages...) statically verifies that every stage input is
 * produced by an upstream stage with exactly the same data type (only the
 * bootstrapping roles Memory and InputQuery may be supplied by the caller).
 * The composed Pipeline is a graph of stages and data slots. A Plan assigns
 * each stage to a location, places the external data (Memory, InputQuery)
 * and the Output, and attaches at most one communication operation (move or
 * copy) to every slot. Location checking rejects any plan in which a stage
 * consumes a slot that is not resident on its location.
 */
#ifndef HETEROLLM_PIPELINE_H_
#define HETEROLLM_PIPELINE_H_

#include <algorithm>
#include <chrono>
#include <cxxabi.h>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <typeindex>
#include <utility>
#include <vector>

#include "../../../third_party/json.hpp"
#include "data.h"
#include "device.h"
#include "errors.h"
#include "fused.h"
#include "location.h"
#include "stage.h"

namespace heterollm {

using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------

enum class CommKind : uint8_t { NONE, MOVE, COPY };

inline const char* comm_name(CommKind k) {
    return k == CommKind::MOVE ? "move" : k == CommKind::COPY ? "copy" : "none";
}

struct CommOp {
    CommKind kind = CommKind::NONE;
    Location to = Location::HOST;
    bool operator==(const CommOp& o) const { return kind == o.kind && (kind == CommKind::NONE || to == o.to); }
};

/// Stage and data mapping: the decision variables of the explorer (Eq. 3).
struct Plan {
    std::map<std::string, Location> stages;  ///< stage name -> location (delta_s^d)
    std::map<std::string, Location> data;    ///< external slot / output slot -> location (l_m, l_i, l_o)
    std::map<std::string, CommOp> comm;      ///< slot -> communication op applied after production (C)

    bool operator==(const Plan& o) const { return stages == o.stages && data == o.data && comm == o.comm; }
    bool operator!=(const Plan& o) const { return !(*this == o); }

    json to_json() const {
        json j;
        j["stages"] = json::object();
        j["data"] = json::object();
        j["comm"] = json::object();
        for (auto& [k, v] : stages) j["stages"][k] = to_string(v);
        for (auto& [k, v] : data) j["data"][k] = to_string(v);
        for (auto& [k, v] : comm)
            if (v.kind != CommKind::NONE) j["comm"][k] = {{"op", comm_name(v.kind)}, {"to", to_string(v.to)}};
        return j;
    }

    static Plan from_json(const json& j) {
        Plan p;
        if (j.contains("stages"))
            for (auto& [k, v] : j["stages"].items()) p.stages[k] = location_from_string(v.get<std::string>());
        if (j.contains("data"))
            for (auto& [k, v] : j["data"].items()) p.data[k] = location_from_string(v.get<std::string>());
        if (j.contains("comm"))
            for (auto& [k, v] : j["comm"].items()) {
                std::string op = v.at("op").get<std::string>();
                CommOp c;
                if (op == "move") c.kind = CommKind::MOVE;
                else if (op == "copy") c.kind = CommKind::COPY;
                else if (op == "none") c.kind = CommKind::NONE;
                else throw std::invalid_argument("unknown comm op '" + op + "'");
                if (c.kind != CommKind::NONE) c.to = location_from_string(v.at("to").get<std::string>());
                p.comm[k] = c;
            }
        return p;
    }
};

// ---------------------------------------------------------------------------
// Static composition checks
// ---------------------------------------------------------------------------

namespace detail {

template <typename T, typename Stage>
constexpr bool produces_v = tl_contains<T, typename Stage::outputs>::value;

template <typename T, typename Tuple, size_t... J>
constexpr bool produced_in_(std::index_sequence<J...>) {
    return (false || ... || produces_v<T, std::tuple_element_t<J, Tuple>>);
}
template <typename T, typename Tuple, size_t... J>
constexpr int producer_count_(std::index_sequence<J...>) {
    return (0 + ... + (produces_v<T, std::tuple_element_t<J, Tuple>> ? 1 : 0));
}
template <typename T, typename Tuple, size_t I>
constexpr bool input_bound_() {
    constexpr bool before = produced_in_<T, Tuple>(std::make_index_sequence<I>{});
    constexpr bool anywhere = produced_in_<T, Tuple>(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
    return before || (is_bootstrap_role(T::kRole) && !anywhere);
}
template <typename Tuple, size_t I, typename... Ins>
constexpr bool inputs_bound_(std::tuple<Ins...>*) {
    return (true && ... && input_bound_<Ins, Tuple, I>());
}
template <typename Tuple, size_t... I>
constexpr bool all_bound_(std::index_sequence<I...>) {
    return (true && ... &&
            inputs_bound_<Tuple, I>(static_cast<typename std::tuple_element_t<I, Tuple>::inputs*>(nullptr)));
}
template <typename Tuple, typename... Outs>
constexpr bool outputs_unique_(std::tuple<Outs...>*) {
    return (true && ... &&
            (producer_count_<Outs, Tuple>(std::make_index_sequence<std::tuple_size_v<Tuple>>{}) == 1));
}
template <typename Tuple, size_t... I>
constexpr bool unique_producers_(std::index_sequence<I...>) {
    return (true && ... &&
            outputs_unique_<Tuple>(static_cast<typename std::tuple_element_t<I, Tuple>::outputs*>(nullptr)));
}

}  // namespace detail

/// True iff every stage input is bound to an upstream producer of exactly the
/// same type (or is a bootstrapping Memory/InputQuery supplied externally).
template <typename... Stages>
constexpr bool inputs_bound_v =
    detail::all_bound_<std::tuple<Stages...>>(std::make_index_sequence<sizeof...(Stages)>{});
/// True iff no data type is produced by two stages.
template <typename... Stages>
constexpr bool unique_producers_v =
    detail::unique_producers_<std::tuple<Stages...>>(std::make_index_sequence<sizeof...(Stages)>{});
template <typename... Stages>
constexpr bool is_composable_v = inputs_bound_v<Stages...> && unique_producers_v<Stages...>;

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

struct Slot {
    std::string name;
    DataRole role;
    std::type_index type;
    std::string type_name;
    int producer = -1;           ///< stage index, -1 for external (caller-supplied) data
    std::vector<int> consumers;  ///< stage indices
    bool persistent = false;     ///< built once by read_memory and reused across forwards
    std::shared_ptr<DataBase> data;

    bool external() const { return producer < 0; }
    bool is_output() const { return consumers.empty(); }
};

struct RunStats {
    std::map<std::string, double> stage_us;
    std::vector<TransferRecord> transfers;
    double total_us = 0.0;

    json to_json() const {
        json j;
        j["stage_us"] = stage_us;
        j["total_us"] = total_us;
        j["transfers"] = json::array();
        for (auto& t : transfers)
            j["transfers"].push_back({{"slot", t.tag}, {"src", to_string(t.src)}, {"dst", to_string(t.dst)},
                                      {"bytes", t.bytes}, {"us", t.us}});
        return j;
    }
};

class Pipeline {
public:
    explicit Pipeline(std::vector<std::shared_ptr<BaseStage>> stages) : stages_(std::move(stages)) { build_graph_(); }

    // ---- structure ----------------------------------------------------------
    const std::vector<std::shared_ptr<BaseStage>>& stages() const { return stages_; }
    const std::vector<Slot>& slots() const { return slots_; }
    const Slot& slot(const std::string& name) const { return slots_.at(slot_index(name)); }
    size_t slot_index(const std::string& name) const {
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].name == name) return i;
        throw std::out_of_range("pipeline has no slot '" + name + "'");
    }
    BaseStage& stage(const std::string& name) { return *stages_.at(stage_index(name)); }
    size_t stage_index(const std::string& name) const {
        for (size_t i = 0; i < stages_.size(); ++i)
            if (stages_[i]->name() == name) return i;
        throw std::out_of_range("pipeline has no stage '" + name + "'");
    }
    bool memory_phase(size_t stage) const { return memory_phase_.at(stage); }

    DataBase& data(const std::string& slot_name) { return *slots_.at(slot_index(slot_name)).data; }
    template <typename T> T& get() {
        for (auto& s : slots_)
            if (s.type == std::type_index(typeid(T))) return static_cast<T&>(*s.data);
        throw std::out_of_range("pipeline has no slot of the requested type");
    }

    // ---- plans ----------------------------------------------------------------
    /// Homogeneous plan: every stage and data object on `l`, no communication.
    Plan uniform_plan(Location l) const {
        Plan p;
        for (auto& s : stages_) p.stages[s->name()] = l;
        for (auto& s : slots_)
            if (s.external() || s.is_output()) p.data[s.name] = l;
        return p;
    }

    /// Fill unspecified fields: external data defaults to its first consumer's
    /// location, the output stays with its producer, missing comm = none.
    Plan complete(Plan p) const {
        for (auto& s : stages_)
            if (!p.stages.count(s->name())) p.stages[s->name()] = s->device();
        for (auto& s : slots_) {
            if (s.external() && !p.data.count(s.name))
                p.data[s.name] = s.consumers.empty() ? Location::HOST : p.stages[stages_[s.consumers[0]]->name()];
            if (s.is_output() && !s.external() && !p.data.count(s.name)) {
                const CommOp op = p.comm.count(s.name) ? p.comm[s.name] : CommOp{};
                p.data[s.name] = op.kind != CommKind::NONE ? op.to : p.stages[stages_[s.producer]->name()];
            }
        }
        return p;
    }

    /// Opt-in helper for hand-written plans: add the minimal transfer for every
    /// slot whose consumers (or output location) are not all on its source
    /// (move if the source no longer needs it, copy otherwise). Plans are never
    /// patched implicitly: location checking rejects missing transfers.
    Plan insert_transfers(Plan p) const {
        p = complete(p);
        for (auto& s : slots_) {
            if (p.comm.count(s.name) && p.comm.at(s.name).kind != CommKind::NONE) continue;
            Location src = s.external() ? p.data.at(s.name) : p.stages.at(stages_[s.producer]->name());
            std::set<Location> need;
            for (int c : s.consumers) need.insert(p.stages.at(stages_[c]->name()));
            if (s.is_output() && !s.external()) need.insert(p.data.at(s.name));
            need.erase(src);
            if (need.empty()) continue;
            if (need.size() > 1) throw LocationError("slot '" + s.name + "' is consumed on more than two locations");
            bool keep = false;
            for (int c : s.consumers) keep |= p.stages.at(stages_[c]->name()) == src;
            p.comm[s.name] = CommOp{keep ? CommKind::COPY : CommKind::MOVE, *need.begin()};
        }
        return p;
    }

    /// Location checking: every violation of the plan, empty if valid.
    std::vector<std::string> violations(const Plan& p) const {
        std::vector<std::string> v;
        for (auto& [name, _] : p.stages)
            if (!has_stage_(name)) v.push_back("plan names unknown stage '" + name + "'");
        for (auto& [name, _] : p.data)
            if (!has_slot_(name) || !(slot(name).external() || slot(name).is_output()))
                v.push_back("plan places '" + name + "', which is not an external or output slot");
        for (auto& [name, _] : p.comm)
            if (!has_slot_(name)) v.push_back("plan has comm for unknown slot '" + name + "'");
        for (auto& s : stages_)
            if (!p.stages.count(s->name())) v.push_back("stage '" + s->name() + "' has no location");
        if (!v.empty()) return v;

        for (auto& s : slots_) {
            Location src;
            if (s.external()) {
                auto it = p.data.find(s.name);
                if (it == p.data.end()) { v.push_back("external slot '" + s.name + "' has no location"); continue; }
                src = it->second;
            } else {
                src = p.stages.at(stages_[s.producer]->name());
            }
            CommOp op = p.comm.count(s.name) ? p.comm.at(s.name) : CommOp{};
            if (op.kind != CommKind::NONE && op.to == src) {
                v.push_back(std::string(comm_name(op.kind)) + " of '" + s.name + "' to " + to_string(src) +
                            " where it already resides");
                continue;
            }
            std::vector<Location> res = residency_after(src, op);
            auto has = [&](Location l) { return std::find(res.begin(), res.end(), l) != res.end(); };
            for (int c : s.consumers) {
                Location cl = p.stages.at(stages_[c]->name());
                if (!has(cl))
                    v.push_back("stage '" + stages_[c]->name() + "' on " + to_string(cl) + " consumes '" + s.name +
                                "' resident on " + to_string(res) + " (add move/copy)");
            }
            if (s.is_output() && !s.external() && p.data.count(s.name) && !has(p.data.at(s.name)))
                v.push_back("output '" + s.name + "' must end on " + to_string(p.data.at(s.name)) + " but is on " +
                            to_string(res));
        }
        return v;
    }

    void validate(const Plan& p) const {
        auto v = violations(p);
        if (v.empty()) return;
        std::ostringstream os;
        os << "location check failed:";
        for (auto& m : v) os << "\n  - " << m;
        throw LocationError(os.str());
    }

    /// Update stage and data locations; migrates persistent data already built.
    void apply_plan(const Plan& plan) {
        Plan p = complete(plan);
        validate(p);
        plan_ = p;
        for (auto& s : stages_) s->set_device(p.stages.at(s->name()));
        has_plan_ = true;
        for (auto& s : slots_)
            if (s.persistent && built_) s.data->ensure_residency(required_residency_(s), "migrate:" + s.name);
    }
    const Plan& plan() const { return plan_; }

    // ---- execution -------------------------------------------------------------
    /// Build the persistent structures (stages that only depend on Memory).
    RunStats read_memory() { return run_phase_(true); }
    /// Run the query-dependent stages and return their statistics.
    RunStats forward() { return run_phase_(false); }

    /// Graph description consumed by the explorer and the Python layer.
    json describe() const {
        json j;
        j["stages"] = json::array();
        for (size_t i = 0; i < stages_.size(); ++i) {
            auto& s = *stages_[i];
            json st{{"name", s.name()}, {"kind", stage_kind_name(s.kind())}, {"phase", memory_phase_[i] ? "memory" : "query"},
                    {"cpp_type", demangle_(typeid(s).name())}};
            st["input_types"] = json::array();
            st["output_types"] = json::array();
            for (auto& sp : s.input_specs()) st["input_types"].push_back(demangle_(sp.type.name()));
            for (auto& sp : s.output_specs()) st["output_types"].push_back(demangle_(sp.type.name()));
            st["covers"] = json::array();
            for (auto k : s.covers()) st["covers"].push_back(stage_kind_name(k));
            st["inputs"] = json::array();
            st["outputs"] = json::array();
            for (auto& sp : s.input_specs()) st["inputs"].push_back(sp.slot);
            for (auto& sp : s.output_specs()) st["outputs"].push_back(sp.slot);
            st["native"] = json::array();
            for (Location l : kAccelerators)
                if (s.has_native(l)) st["native"].push_back(to_string(l));
            j["stages"].push_back(st);
        }
        j["slots"] = json::array();
        for (auto& s : slots_) {
            json sl{{"name", s.name}, {"role", role_name(s.role)}, {"type", s.type_name},
                    {"external", s.external()}, {"persistent", s.persistent}, {"bytes", s.data->bytes()}};
            sl["producer"] = s.external() ? json(nullptr) : json(stages_[s.producer]->name());
            sl["consumers"] = json::array();
            for (int c : s.consumers) sl["consumers"].push_back(stages_[c]->name());
            sl["consumer_bytes"] = json::object();  // bytes of the fields each consumer reads
            for (int c : s.consumers)
                sl["consumer_bytes"][stages_[c]->name()] = s.data->bytes_of(stages_[c]->input_fields(std::type_index(typeid(*s.data))));
            j["slots"].push_back(sl);
        }
        return j;
    }

    static std::vector<Location> residency_after(Location src, const CommOp& op) {
        if (op.kind == CommKind::MOVE) return {op.to};
        if (op.kind == CommKind::COPY) return {src, op.to};
        return {src};
    }

private:
    static std::string demangle_(const char* mangled) {
        int status = 0;
        char* d = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
        std::string out = (status == 0 && d) ? d : mangled;
        std::free(d);
        return out;
    }
    bool has_stage_(const std::string& n) const {
        for (auto& s : stages_) if (s->name() == n) return true;
        return false;
    }
    bool has_slot_(const std::string& n) const {
        for (auto& s : slots_) if (s.name == n) return true;
        return false;
    }

    void build_graph_() {
        std::map<std::type_index, size_t> by_type;
        auto slot_for = [&](const SlotSpec& sp) -> size_t {
            auto it = by_type.find(sp.type);
            if (it != by_type.end()) return it->second;
            for (auto& s : slots_)
                if (s.name == sp.slot)
                    throw TypeError("two different data types share slot name '" + sp.slot +
                                    "'; give custom types distinct roles or type names");
            slots_.push_back(Slot{sp.slot, sp.role, sp.type, sp.type_name, -1, {}, false, nullptr});
            by_type.emplace(sp.type, slots_.size() - 1);
            return slots_.size() - 1;
        };
        for (size_t i = 0; i < stages_.size(); ++i) {
            for (auto& sp : stages_[i]->input_specs()) slots_[slot_for(sp)].consumers.push_back(static_cast<int>(i));
            auto outs = stages_[i]->make_outputs();
            auto specs = stages_[i]->output_specs();
            for (size_t k = 0; k < specs.size(); ++k) {
                Slot& s = slots_[slot_for(specs[k])];
                s.producer = static_cast<int>(i);
                s.data = outs[k];
            }
            for (size_t j = 0; j + 1 <= i; ++j)
                if (stages_[j]->name() == stages_[i]->name())
                    throw TypeError("duplicate stage name '" + stages_[i]->name() + "'");
        }
        // External slots get their storage from the consuming stage's input type.
        for (size_t i = 0; i < stages_.size(); ++i) {
            auto specs = stages_[i]->input_specs();
            std::vector<std::shared_ptr<DataBase>> objs;
            for (size_t k = 0; k < specs.size(); ++k) {
                Slot& s = slots_[by_type.at(specs[k].type)];
                if (s.data) continue;
                if (objs.empty()) objs = stages_[i]->make_inputs();
                s.data = objs[k];
            }
        }
        // Phases: a stage whose inputs are all persistent belongs to read_memory.
        memory_phase_.assign(stages_.size(), false);
        for (auto& s : slots_) s.persistent = s.external() && s.role == DataRole::MEMORY;
        for (size_t i = 0; i < stages_.size(); ++i) {
            bool all_persistent = true;
            for (auto& sp : stages_[i]->input_specs()) all_persistent &= slots_[by_type.at(sp.type)].persistent;
            memory_phase_[i] = all_persistent;
            if (all_persistent)
                for (auto& sp : stages_[i]->output_specs()) slots_[by_type.at(sp.type)].persistent = true;
        }
    }

    std::vector<Location> required_residency_(const Slot& s) const {
        Location src = s.external() ? plan_.data.at(s.name) : plan_.stages.at(stages_[s.producer]->name());
        CommOp op = plan_.comm.count(s.name) ? plan_.comm.at(s.name) : CommOp{};
        return residency_after(src, op);
    }

    /// Load caller-supplied data onto its planned location ("load:" transfer),
    /// then apply the slot's comm op (a pipeline transfer, tagged by slot name).
    void place_external_(Slot& s) {
        auto want = required_residency_(s);
        auto res = s.data->residency();
        if (std::set<Location>(want.begin(), want.end()) == std::set<Location>(res.begin(), res.end())) return;
        Location home = plan_.data.at(s.name);
        if (!s.data->resident_on(home)) s.data->copy(res.front(), home, "load:" + s.name);
        CommOp op = plan_.comm.count(s.name) ? plan_.comm.at(s.name) : CommOp{};
        if (op.kind != CommKind::NONE && !s.data->resident_on(op.to))
            s.data->copy(home, op.to, s.name, fields_on_(s, op.to));
        s.data->ensure_residency(want);
    }

    /// Fields of slot s that its consumers placed on l read (all if none is there).
    uint64_t fields_on_(const Slot& s, Location l) const {
        uint64_t m = 0;
        const std::type_index t(typeid(*s.data));
        for (int c : s.consumers)
            if (stages_[c]->device() == l) m |= stages_[c]->input_fields(t);
        return m ? m : ~uint64_t(0);
    }

    void apply_comm_(Slot& s) {
        CommOp op = plan_.comm.count(s.name) ? plan_.comm.at(s.name) : CommOp{};
        Location src = stages_[s.producer]->device();
        if (op.kind == CommKind::MOVE) s.data->move(src, op.to, s.name);
        else if (op.kind == CommKind::COPY) s.data->copy(src, op.to, s.name, fields_on_(s, op.to));
    }

    RunStats run_phase_(bool memory) {
        if (!has_plan_) apply_plan(uniform_plan(Location::HOST));
        auto& rt = UnifiedRuntime::get();
        rt.take_transfers();
        RunStats st;
        auto t0 = std::chrono::steady_clock::now();
        // Bring external / persistent data where the plan expects it.
        for (auto& s : slots_) {
            bool needed = false;
            for (int c : s.consumers) needed |= memory_phase_[c] == memory;
            if (!needed) continue;
            if (s.external()) place_external_(s);
            else if (s.persistent && !memory) s.data->ensure_residency(required_residency_(s), "migrate:" + s.name);
        }
        for (size_t i = 0; i < stages_.size(); ++i) {
            if (memory_phase_[i] != memory) continue;
            std::vector<DataBase*> ins, outs;
            for (auto& sp : stages_[i]->input_specs()) ins.push_back(slots_[slot_index(sp.slot)].data.get());
            for (auto& sp : stages_[i]->output_specs()) outs.push_back(slots_[slot_index(sp.slot)].data.get());
            stages_[i]->execute_erased(ins, outs);
            st.stage_us[stages_[i]->name()] = stages_[i]->last_latency_us();
            for (auto& sp : stages_[i]->output_specs()) apply_comm_(slots_[slot_index(sp.slot)]);
        }
        if (memory) built_ = true;
        st.total_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        // One record per slot transfer (data objects move field by field).
        for (auto& t : rt.take_transfers()) {
            if (!st.transfers.empty() && st.transfers.back().tag == t.tag && st.transfers.back().src == t.src &&
                st.transfers.back().dst == t.dst) {
                st.transfers.back().bytes += t.bytes;
                st.transfers.back().us += t.us;
            } else {
                st.transfers.push_back(t);
            }
        }
        return st;
    }

    std::vector<std::shared_ptr<BaseStage>> stages_;
    std::vector<Slot> slots_;
    std::vector<bool> memory_phase_;
    Plan plan_;
    bool has_plan_ = false;
    bool built_ = false;
};

/// compose_pipe([Stage1, ...]): compose a memory processing pipeline instance.
/// Fails to compile when a stage input is not produced upstream with exactly
/// the same data type (Fig. 5, type checking).
template <typename... Stages>
Pipeline compose_pipe(std::shared_ptr<Stages>... stages) {
    static_assert(sizeof...(Stages) > 0, "compose_pipe needs at least one stage");
    static_assert(inputs_bound_v<Stages...>,
                  "compose_pipe: a stage input is not produced by any upstream stage with the same data type "
                  "(only Memory and InputQuery may be supplied externally)");
    static_assert(unique_producers_v<Stages...>, "compose_pipe: a data type is produced by more than one stage");
    return Pipeline({std::static_pointer_cast<BaseStage>(stages)...});
}

}  // namespace heterollm

#endif  // HETEROLLM_PIPELINE_H_
