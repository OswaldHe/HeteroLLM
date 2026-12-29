/**
 * @file stream.h
 * @brief Token-stream scheduling: queries (decode tokens of independent
 *        requests) that arrive one by one are processed in groups as they
 *        come, instead of one batch of the whole set.
 *
 * A pipeline is split into its front stages (ComputeRel + Retrieval, runnable
 * on the DF or the dense unit) and its back stage (ApplyMem, on the dense
 * unit). Three policies:
 *
 *   DENSE_ONLY  one dense worker: whenever it is free, every arrived query
 *               (at most dense_cap) goes through front and back stages on it
 *               (GPU-centric continuous batching).
 *   STATIC      one worker at a time: whenever free, every arrived query
 *               (at most dense_cap) is mapped like the runtime's per-input
 *               dispatch (Section VI) does, front stages on whichever unit
 *               the latency model says is faster for that group, then back
 *               stages; the units never run at the same time.
 *   DYNAMIC     two workers. The DF worker runs the front stages of arrived
 *               queries (at most route_cap per call) while the dense worker
 *               runs the back stage of queries routed earlier (at most
 *               apply_cap per call: in routing order, or with reuse grouped by
 *               the memory they read, StreamOps::keys). When the dense worker has
 *               nothing routed and the DF worker is busy, it routes arrived
 *               queries itself if the model says it finishes them sooner than
 *               the DF unit would (steal).
 *
 * The scheduler only decides and times; StreamOps binds it to a pipeline
 * (data objects per group, stage calls). Front and back calls of one unit
 * never overlap; the DF and dense workers run in their own threads.
 */
#ifndef HETEROLLM_RUNTIME_STREAM_H_
#define HETEROLLM_RUNTIME_STREAM_H_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../../../../third_party/json.hpp"
#include "heterollm/location.h"

namespace heterollm {
namespace runtime {

/// Latency (us) of a stage for a group of n queries: piecewise linear through
/// measured (n, us) points, constant below the first and extrapolated past the last.
struct BatchLatency {
    std::vector<std::pair<double, double>> points;

    bool empty() const { return points.empty(); }
    double operator()(double n) const {
        if (points.empty()) return 0.0;
        if (n <= points.front().first || points.size() == 1) return points.front().second;
        for (size_t i = 1; i < points.size(); ++i)
            if (n <= points[i].first) {
                const auto& [x0, y0] = points[i - 1];
                const auto& [x1, y1] = points[i];
                return y0 + (y1 - y0) * (n - x0) / (x1 - x0);
            }
        const auto& [x0, y0] = points[points.size() - 2];
        const auto& [x1, y1] = points.back();
        return y1 + (y1 - y0) / (x1 - x0) * (n - x1);
    }
    /// The group size in [1, max_n] with the lowest latency per query.
    size_t cheapest(size_t max_n) const {
        size_t best = 1;
        double best_per = std::numeric_limits<double>::infinity();
        for (size_t n = 1; n <= max_n; ++n) {
            const double per = (*this)(static_cast<double>(n)) / static_cast<double>(n);
            if (per < best_per - 1e-9) best_per = per, best = n;
        }
        return best;
    }
};

struct StreamPolicy {
    enum class Kind { DENSE_ONLY, STATIC, DYNAMIC };
    Kind kind = Kind::DYNAMIC;
    size_t route_cap = 16;  ///< queries per DF front call (DYNAMIC)
    size_t apply_cap = 0;   ///< queries per back call (DYNAMIC); 0: route_cap
    size_t dense_cap = 0;   ///< queries per group of DENSE_ONLY / STATIC / stolen work; 0: every arrived query
    bool steal = true;      ///< DYNAMIC: the dense worker may run front stages
    /// DYNAMIC: back groups by shared keys (StreamOps::keys, e.g. the experts a token selected)
    /// instead of routing order; the oldest routed query is always in the group, and routed
    /// queries whose keys the group reads anyway join it past apply_cap.
    bool reuse = false;
    /// DYNAMIC + reuse: a back group smaller than apply_cap waits up to this long after its
    /// oldest query was routed while more queries are still to be routed (a fuller group shares more).
    double max_wait_us = 0.0;
    double transfer_us = 0.0;  ///< model: cost of moving a DF front result to the dense unit
    BatchLatency front_df, front_dense, back;  ///< latency models (us per group of n)

    static Kind kind_from(const std::string& s) {
        if (s == "dense" || s == "dense_only" || s == "gpu") return Kind::DENSE_ONLY;
        if (s == "static") return Kind::STATIC;
        return Kind::DYNAMIC;
    }
    static std::string name(Kind k) {
        return k == Kind::DENSE_ONLY ? "dense_only" : k == Kind::STATIC ? "static" : "dynamic";
    }
};

/// One group of queries and where and when its stages ran (us since the stream started).
struct StreamGroup {
    std::vector<size_t> queries;
    Location front = Location::DENSE;
    double front_start = 0, front_end = 0, back_start = 0, back_end = 0;
};

struct StreamResult {
    std::string policy;
    std::vector<double> arrival_us, done_us;  ///< per query
    std::vector<StreamGroup> groups;           ///< front groups, in start order
    std::vector<StreamGroup> backs;            ///< back calls (DYNAMIC: may join front groups)

    double makespan_us() const {
        if (done_us.empty()) return 0.0;
        return *std::max_element(done_us.begin(), done_us.end()) -
               *std::min_element(arrival_us.begin(), arrival_us.end());
    }
    std::vector<double> latencies() const {
        std::vector<double> l(done_us.size());
        for (size_t i = 0; i < l.size(); ++i) l[i] = done_us[i] - arrival_us[i];
        return l;
    }
    double mean_latency_us() const {
        auto l = latencies();
        return l.empty() ? 0.0 : std::accumulate(l.begin(), l.end(), 0.0) / static_cast<double>(l.size());
    }
    double latency_percentile_us(double p) const {
        auto l = latencies();
        if (l.empty()) return 0.0;
        std::sort(l.begin(), l.end());
        const size_t i = std::min(l.size() - 1, static_cast<size_t>(std::ceil(p / 100.0 * static_cast<double>(l.size()))) - (p > 0 ? 1 : 0));
        return l[i];
    }
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["policy"] = policy;
        j["queries"] = done_us.size();
        j["makespan_us"] = makespan_us();
        j["mean_latency_us"] = mean_latency_us();
        j["p50_latency_us"] = latency_percentile_us(50);
        j["p99_latency_us"] = latency_percentile_us(99);
        size_t df = 0;
        for (const auto& g : groups) df += g.front == Location::DF ? g.queries.size() : 0;
        j["front_groups"] = groups.size();
        j["front_on_df"] = df;
        j["back_calls"] = backs.size();
        return j;
    }
};

/// The pipeline-specific work the scheduler drives (an adapter binds it to stages and data).
struct StreamOps {
    /// Front stages of queries q on the DF unit; the adapter keeps their results per query.
    std::function<void(const std::vector<size_t>& q)> front_df;
    /// Back stage on the dense unit for queries q, whose front stages ran on the DF unit.
    std::function<void(const std::vector<size_t>& q)> back;
    /// Front and back stages of queries q on the dense unit.
    std::function<void(const std::vector<size_t>& q)> dense;
    /// Optional (StreamPolicy::reuse): the items of memory query q's back stage reads (e.g. the
    /// experts it selected), known once its front stages ran.
    std::function<std::vector<int>(size_t q)> keys;
};

namespace detail {

class StreamClock {
public:
    StreamClock() : t0_(std::chrono::steady_clock::now()) {}
    double now() const { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0_).count(); }
    std::chrono::steady_clock::time_point at(double us) const {
        return t0_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::micro>(us));
    }

private:
    std::chrono::steady_clock::time_point t0_;
};

inline std::vector<size_t> range_of(size_t first, size_t n) {
    std::vector<size_t> q(n);
    std::iota(q.begin(), q.end(), first);
    return q;
}

}  // namespace detail

/// Run the queries arriving at arrival_us (ascending, us after the start) under the policy.
inline StreamResult run_stream(const std::vector<double>& arrival_us, const StreamPolicy& pol, const StreamOps& ops) {
    using Kind = StreamPolicy::Kind;
    if (!std::is_sorted(arrival_us.begin(), arrival_us.end())) throw std::invalid_argument("run_stream: arrivals must be ascending");
    const size_t N = arrival_us.size();
    StreamResult res;
    res.policy = StreamPolicy::name(pol.kind);
    res.arrival_us = arrival_us;
    res.done_us.assign(N, 0.0);
    if (N == 0) return res;
    detail::StreamClock clk;
    auto arrived_from = [&](size_t first, double t, size_t cap) {  // queries [first, end) arrived by t
        size_t e = static_cast<size_t>(std::upper_bound(arrival_us.begin() + static_cast<long>(first), arrival_us.end(), t) -
                                       arrival_us.begin());
        if (cap) e = std::min(e, first + cap);
        return e;
    };

    if (pol.kind != Kind::DYNAMIC) {  // one worker, one unit at a time
        size_t next = 0;
        while (next < N) {
            std::this_thread::sleep_until(clk.at(arrival_us[next]));
            const size_t e = std::max(arrived_from(next, clk.now(), pol.dense_cap), next + 1);
            StreamGroup g;
            g.queries = detail::range_of(next, e - next);
            const double n = static_cast<double>(e - next);
            const bool df = pol.kind == Kind::STATIC && ops.front_df && !pol.front_df.empty() &&
                            pol.front_df(n) + pol.transfer_us < pol.front_dense(n);
            g.front = df ? Location::DF : Location::DENSE;
            g.front_start = clk.now();
            if (df) {
                ops.front_df(g.queries);
                g.front_end = g.back_start = clk.now();
                ops.back(g.queries);
            } else {
                ops.dense(g.queries);
                g.front_end = g.back_start = g.front_start;
            }
            g.back_end = clk.now();
            for (size_t q : g.queries) res.done_us[q] = g.back_end;
            res.backs.push_back(g);
            res.groups.push_back(std::move(g));
            next = e;
        }
        return res;
    }

    // ---- DYNAMIC: a DF worker (front stages) and a dense worker (back stages, steals) ----
    const size_t apply_cap = pol.apply_cap ? pol.apply_cap : std::max<size_t>(pol.route_cap, 1);
    std::mutex mu;
    std::condition_variable cv;
    size_t next = 0;            // first query whose front stages are not claimed
    double df_busy_until = -1;  // model estimate of the DF worker's current call end (-1: idle)
    std::vector<size_t> pool;   // routed queries waiting for their back stage, in routing order
    std::vector<double> routed_at(N, 0.0);
    std::vector<std::vector<int>> qkeys(N);
    std::vector<double> back_start(N, 0.0);
    size_t applied = 0;  // queries whose back stage finished
    std::exception_ptr err;
    const bool by_keys = pol.reuse && static_cast<bool>(ops.keys);

    auto fail = [&](std::exception_ptr e) {
        std::lock_guard<std::mutex> g(mu);
        if (!err) err = e;
        next = N;
        cv.notify_all();
    };

    // The next back group: the first apply_cap routed queries, or (reuse) the oldest query with
    // the queries sharing its keys, then the keys most queries share; queries reading no other
    // keys than those ride along.
    auto pick = [&]() {
        std::vector<size_t> q;
        if (!by_keys) {
            const size_t n = std::min(apply_cap, pool.size());
            q.assign(pool.begin(), pool.begin() + static_cast<long>(n));
            pool.erase(pool.begin(), pool.begin() + static_cast<long>(n));
            return q;
        }
        std::map<int, std::vector<size_t>> by;
        std::vector<char> taken(pool.size(), 0);
        for (size_t i = 0; i < pool.size(); ++i)
            for (int k : qkeys[pool[i]]) by[k].push_back(i);
        auto take = [&](size_t i) {
            if (!taken[i] && q.size() < apply_cap) taken[i] = 1, q.push_back(pool[i]);
        };
        take(0);
        for (int k : qkeys[pool[0]])
            for (size_t i : by[k]) take(i);
        while (q.size() < apply_cap) {
            int best = 0;
            size_t best_n = 0;
            for (const auto& [k, v] : by) {
                size_t n = 0;
                for (size_t i : v) n += !taken[i];
                if (n > best_n) best_n = n, best = k;
            }
            if (!best_n) break;
            for (size_t i : by[best]) take(i);
        }
        // Past the cap: queries that read nothing the group does not read already (keyless ones, or
        // e.g. tokens whose experts the group loads anyway) ride along at no extra memory traffic.
        std::vector<int> used;
        for (size_t i = 0; i < pool.size(); ++i)
            if (taken[i]) used.insert(used.end(), qkeys[pool[i]].begin(), qkeys[pool[i]].end());
        std::sort(used.begin(), used.end());
        for (size_t i = 0; i < pool.size(); ++i)
            if (!taken[i] && std::all_of(qkeys[pool[i]].begin(), qkeys[pool[i]].end(),
                                         [&](int k) { return std::binary_search(used.begin(), used.end(), k); }))
                taken[i] = 1, q.push_back(pool[i]);
        std::vector<size_t> rest;
        for (size_t i = 0; i < pool.size(); ++i)
            if (!taken[i]) rest.push_back(pool[i]);
        pool.swap(rest);
        std::sort(q.begin(), q.end());
        return q;
    };

    std::thread df_worker([&] {
        try {
            std::unique_lock<std::mutex> lk(mu);
            while (!err) {
                if (next >= N) break;
                if (arrival_us[next] > clk.now()) {
                    cv.wait_until(lk, clk.at(arrival_us[next]));
                    continue;
                }
                const size_t first = next, e = std::max(arrived_from(first, clk.now(), pol.route_cap), first + 1);
                next = e;
                StreamGroup g;
                g.queries = detail::range_of(first, e - first);
                g.front = Location::DF;
                g.front_start = clk.now();
                df_busy_until = g.front_start + pol.front_df(static_cast<double>(e - first));
                const size_t gi = res.groups.size();
                res.groups.push_back(g);
                cv.notify_all();  // the dense worker may steal the rest while the DF unit is busy
                lk.unlock();
                ops.front_df(g.queries);
                std::vector<std::vector<int>> ks;
                if (by_keys)
                    for (size_t q : g.queries) ks.push_back(ops.keys(q));
                const double t = clk.now();
                lk.lock();
                res.groups[gi].front_end = t;
                df_busy_until = -1;
                for (size_t i = 0; i < g.queries.size(); ++i) {
                    pool.push_back(g.queries[i]);
                    routed_at[g.queries[i]] = t;
                    if (by_keys) qkeys[g.queries[i]] = std::move(ks[i]);
                }
                cv.notify_all();
            }
        } catch (...) {
            fail(std::current_exception());
        }
    });

    try {
        std::unique_lock<std::mutex> lk(mu);
        while (!err && applied < N) {
            if (!pool.empty()) {
                const double now = clk.now();
                const bool more = next < N || df_busy_until >= 0;  // queries still to be routed
                const double deadline = routed_at[pool.front()] + pol.max_wait_us;
                if (by_keys && pool.size() < apply_cap && more && now < deadline) {  // hold for a fuller group
                    cv.wait_until(lk, clk.at(deadline));
                    continue;
                }
                StreamGroup b;
                b.front = Location::DF;
                b.queries = pick();
                b.back_start = now;
                lk.unlock();
                ops.back(b.queries);
                const double t = clk.now();
                lk.lock();
                b.back_end = t;
                for (size_t q : b.queries) res.done_us[q] = t, back_start[q] = b.back_start;
                applied += b.queries.size();
                res.backs.push_back(std::move(b));
                continue;
            }
            const double now = clk.now();
            if (pol.steal && ops.dense && !pol.front_dense.empty() && next < N && arrival_us[next] <= now &&
                df_busy_until >= 0) {
                // every arrived query (at most dense_cap): a backlog the DF unit would route group by
                // group goes to the dense unit in one call when the model says that is sooner
                const size_t first = next, e = std::max(arrived_from(first, now, pol.dense_cap), first + 1);
                const double n = static_cast<double>(e - first);
                const double via_df = (df_busy_until - now) + std::ceil(n / static_cast<double>(std::max<size_t>(pol.route_cap, 1))) *
                                                                  pol.front_df(std::min(n, static_cast<double>(std::max<size_t>(pol.route_cap, 1)))) +
                                      pol.transfer_us;
                if (pol.front_dense(n) < via_df) {
                    next = e;
                    StreamGroup g;
                    g.queries = detail::range_of(first, e - first);
                    g.front = Location::DENSE;
                    g.front_start = now;
                    const size_t gi = res.groups.size();
                    res.groups.push_back(g);
                    lk.unlock();
                    ops.dense(g.queries);
                    const double t = clk.now();
                    lk.lock();
                    res.groups[gi].front_end = res.groups[gi].back_start = now;
                    res.groups[gi].back_end = t;
                    for (size_t q : g.queries) res.done_us[q] = t;
                    applied += g.queries.size();
                    res.backs.push_back(res.groups[gi]);
                    continue;
                }
            }
            // Nothing to do: wait for routed queries, or (steal) the next arrival / the DF call's end.
            if (pol.steal && next < N && arrival_us[next] > now) cv.wait_until(lk, clk.at(arrival_us[next]));
            else if (pol.steal && next < N && df_busy_until >= 0) cv.wait_until(lk, clk.at(std::max(now + 20.0, df_busy_until)));
            else cv.wait(lk, [&] { return err || !pool.empty() || (pol.steal && next < N && df_busy_until >= 0); });
        }
    } catch (...) {
        fail(std::current_exception());
    }
    df_worker.join();
    if (err) std::rethrow_exception(err);
    for (auto& g : res.groups)  // a routed group's back stage: from its first query's start to its last one's end
        if (g.front == Location::DF) {
            g.back_start = std::numeric_limits<double>::infinity();
            g.back_end = 0.0;
            for (size_t q : g.queries) {
                g.back_start = std::min(g.back_start, back_start[q]);
                g.back_end = std::max(g.back_end, res.done_us[q]);
            }
        }
    return res;
}

}  // namespace runtime
}  // namespace heterollm

#endif  // HETEROLLM_RUNTIME_STREAM_H_
