/**
 * @file strategy.h
 * @brief Dispatch strategy database and input-aware runtime scheduler (Section VI).
 *
 * The explorer writes, per (pipeline, system), a list of entries mapping
 * ranges of the input environment (e.g. sequence length, batch size) to a
 * deployment plan. Ranges with the same computational properties share one
 * entry. The scheduler retrieves the entry matching the detected environment;
 * when the environment is predictable (e.g. decoding grows the sequence by one
 * token per step) it only re-queries the database once the environment leaves
 * the current entry's range, then switches the stage and data locations.
 */
#ifndef HETEROLLM_RUNTIME_STRATEGY_H_
#define HETEROLLM_RUNTIME_STRATEGY_H_

#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "heterollm/pipeline.h"

namespace heterollm {
namespace runtime {

using Env = std::map<std::string, int64_t>;

inline std::string env_to_string(const Env& env) {
    std::string s;
    for (auto& [k, v] : env) s += (s.empty() ? "" : ",") + k + "=" + std::to_string(v);
    return s;
}

struct StrategyEntry {
    /// key -> [lo, hi) ; hi < 0 means unbounded. Keys absent from `when` match anything.
    std::map<std::string, std::pair<int64_t, int64_t>> when;
    Plan plan;
    double estimate_us = 0.0;
    std::string source;  ///< "modeled", "profiled" or "mixed"

    bool contains(const Env& env) const {
        for (auto& [k, r] : when) {
            auto it = env.find(k);
            if (it == env.end()) return false;
            if (it->second < r.first || (r.second >= 0 && it->second >= r.second)) return false;
        }
        return true;
    }
};

class StrategyDB {
public:
    std::string pipeline;
    std::string system;
    std::vector<StrategyEntry> entries;

    static StrategyDB from_json(const json& j) {
        StrategyDB db;
        db.pipeline = j.value("pipeline", "");
        db.system = j.value("system", "");
        for (auto& e : j.at("entries")) {
            StrategyEntry se;
            if (e.contains("when"))
                for (auto& [k, v] : e["when"].items()) {
                    int64_t hi = v.at(1).is_null() ? -1 : v.at(1).get<int64_t>();
                    se.when[k] = {v.at(0).get<int64_t>(), hi};
                }
            se.plan = Plan::from_json(e.at("plan"));
            se.estimate_us = e.value("estimate_us", 0.0);
            se.source = e.value("source", "");
            db.entries.push_back(std::move(se));
        }
        return db;
    }

    static StrategyDB load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw Error("cannot open strategy database " + path);
        json j;
        f >> j;
        return from_json(j);
    }

    json to_json() const {
        json j{{"pipeline", pipeline}, {"system", system}, {"entries", json::array()}};
        for (auto& e : entries) {
            json w = json::object();
            for (auto& [k, r] : e.when) w[k] = {r.first, r.second < 0 ? json(nullptr) : json(r.second)};
            j["entries"].push_back({{"when", w}, {"plan", e.plan.to_json()}, {"estimate_us", e.estimate_us},
                                    {"source", e.source}});
        }
        return j;
    }

    /// Strategy retrieval: first entry whose ranges contain `env`.
    const StrategyEntry* lookup(const Env& env) const {
        for (auto& e : entries)
            if (e.contains(env)) return &e;
        return nullptr;
    }
};

class Scheduler {
public:
    explicit Scheduler(StrategyDB db) : db_(std::move(db)) {}

    /// Pick the strategy for `env` and update stage/data locations if it changed.
    /// Returns true when the plan was switched.
    bool update(Pipeline& p, const Env& env) {
        if (current_ && current_->contains(env)) {
            ++skipped_;
            return false;
        }
        ++lookups_;
        const StrategyEntry* e = db_.lookup(env);
        if (!e) throw Error("dispatch strategy database has no entry for " + env_to_string(env));
        current_ = e;
        if (applied_ && e->plan == p.plan()) return false;
        p.apply_plan(e->plan);
        applied_ = true;
        ++switches_;
        switch_log_.push_back(env);
        return true;
    }

    const StrategyDB& db() const { return db_; }
    const StrategyEntry* current() const { return current_; }
    size_t lookups() const { return lookups_; }
    size_t skipped() const { return skipped_; }
    size_t switches() const { return switches_; }
    const std::vector<Env>& switch_log() const { return switch_log_; }

private:
    StrategyDB db_;
    const StrategyEntry* current_ = nullptr;
    bool applied_ = false;
    size_t lookups_ = 0, skipped_ = 0, switches_ = 0;
    std::vector<Env> switch_log_;
};

}  // namespace runtime
}  // namespace heterollm

#endif  // HETEROLLM_RUNTIME_STRATEGY_H_
