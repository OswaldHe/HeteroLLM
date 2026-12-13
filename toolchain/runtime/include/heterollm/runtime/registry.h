/**
 * @file registry.h
 * @brief Registry of predefined pipeline instances (the kernel library) and
 *        the C++ deployment object behind `hl.load(name)`.
 */
#ifndef HETEROLLM_RUNTIME_REGISTRY_H_
#define HETEROLLM_RUNTIME_REGISTRY_H_

#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "heterollm/pipeline.h"
#include "strategy.h"

namespace heterollm {
namespace runtime {

/// Construction parameters of a pipeline instance (from Python kwargs or C++).
struct Params {
    std::map<std::string, double> num;
    std::map<std::string, std::string> str;
    /// Optional float tensors (e.g. projection weights): values + shape.
    std::map<std::string, std::pair<std::vector<float>, std::vector<size_t>>> arrays;

    double get(const std::string& k, double def) const {
        auto it = num.find(k);
        return it == num.end() ? def : it->second;
    }
    int64_t geti(const std::string& k, int64_t def) const { return static_cast<int64_t>(get(k, static_cast<double>(def))); }
    std::string gets(const std::string& k, const std::string& def) const {
        auto it = str.find(k);
        return it == str.end() ? def : it->second;
    }
    /// Array parameter of the given shape, or deterministic random values if absent.
    std::vector<float> array_or_random(const std::string& k, const std::vector<size_t>& shape, uint64_t seed,
                                       float scale) const {
        size_t n = 1;
        for (auto d : shape) n *= d;
        auto it = arrays.find(k);
        if (it != arrays.end()) {
            if (it->second.second != shape) throw TypeError("parameter '" + k + "' has the wrong shape");
            return it->second.first;
        }
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> u(-scale, scale);
        std::vector<float> v(n);
        for (auto& x : v) x = u(rng);
        return v;
    }
};

struct PipelineEntry {
    std::string name;
    std::string description;
    /// Input-environment keys the pipeline's cost depends on, e.g. {"seq_len", "batch"}.
    std::vector<std::string> env_keys;
    std::function<Pipeline(const Params&)> make;
    /// Fill the external slots (Memory, InputQuery) with synthetic data for `env`.
    std::function<void(Pipeline&, const Env&, uint64_t seed, const Params&)> example_inputs;
    /// Hardware-independent input environment detection from the external data.
    std::function<Env(Pipeline&)> detect_env;
};

class Registry {
public:
    static Registry& get() {
        static Registry r;
        return r;
    }
    void add(PipelineEntry e) { entries_[e.name] = std::move(e); }
    const PipelineEntry& at(const std::string& name) const {
        auto it = entries_.find(name);
        if (it == entries_.end()) throw Error("unknown pipeline '" + name + "'");
        return it->second;
    }
    std::vector<std::string> names() const {
        std::vector<std::string> n;
        for (auto& [k, _] : entries_) n.push_back(k);
        return n;
    }

private:
    std::map<std::string, PipelineEntry> entries_;
};

/// Registers every pipeline of the kernel library (defined in library/registry.cpp).
void register_library();

/// A loaded pipeline instance: pipeline + optional input-aware scheduler.
class Deployment {
public:
    Deployment(const std::string& name, const Params& params)
        : entry_(&Registry::get().at(name)), params_(params), pipe_(entry_->make(params)) {}

    Pipeline& pipeline() { return pipe_; }
    const PipelineEntry& entry() const { return *entry_; }
    const Params& params() const { return params_; }

    /// Attach a dispatch strategy database (enables runtime scheduling).
    void set_strategy(StrategyDB db) { sched_ = std::make_unique<Scheduler>(std::move(db)); }
    /// Pin a static plan (disables runtime scheduling).
    void set_plan(const Plan& p) {
        sched_.reset();
        pipe_.apply_plan(p);
    }
    Scheduler* scheduler() { return sched_.get(); }
    Env env() { return entry_->detect_env(pipe_); }

    RunStats read_memory() {
        schedule_();
        return pipe_.read_memory();
    }
    RunStats forward() {
        schedule_();
        return pipe_.forward();
    }

private:
    void schedule_() {
        if (sched_) sched_->update(pipe_, env());
    }

    const PipelineEntry* entry_;
    Params params_;
    Pipeline pipe_;
    std::unique_ptr<Scheduler> sched_;
};

}  // namespace runtime
}  // namespace heterollm

#endif  // HETEROLLM_RUNTIME_REGISTRY_H_
