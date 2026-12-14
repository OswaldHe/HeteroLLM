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
 *               runs the back stage of groups routed earlier (whole routed
 *               groups, at most apply_cap queries). When the dense worker has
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
    size_t apply_cap = 0;   ///< queries per back call (DYNAMIC; whole routed groups, at least one); 0: route_cap
    size_t dense_cap = 0;   ///< queries per group of DENSE_ONLY / STATIC / stolen work; 0: every arrived query
    bool steal = true;      ///< DYNAMIC: the dense worker may run front stages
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
    /// Front stages of queries q on the DF unit; returns a handle to their results.
    std::function<size_t(const std::vector<size_t>& q)> front_df;
    /// Back stage on the dense unit for the queries of the DF front handles h.
    std::function<void(const std::vector<size_t>& h)> back;
    /// Front and back stages of queries q on the dense unit.
    std::function<void(const std::vector<size_t>& q)> dense;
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
                const size_t h = ops.front_df(g.queries);
                g.front_end = g.back_start = clk.now();
                ops.back({h});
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
    size_t next = 0;           // first query whose front stages are not claimed
    double df_busy_until = -1;  // model estimate of the DF worker's current call end (-1: idle)
    struct Routed {
        size_t handle;
        size_t group;  // index in res.groups
    };
    std::deque<Routed> routed;
    size_t applied = 0;  // queries whose back stage finished
    std::exception_ptr err;

    auto fail = [&](std::exception_ptr e) {
        std::lock_guard<std::mutex> g(mu);
        if (!err) err = e;
        next = N;
        cv.notify_all();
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
                lk.unlock();
                const size_t h = ops.front_df(g.queries);
                const double t = clk.now();
                lk.lock();
                res.groups[gi].front_end = t;
                df_busy_until = -1;
                routed.push_back({h, gi});
                cv.notify_all();
            }
        } catch (...) {
            fail(std::current_exception());
        }
    });

    try {
        std::unique_lock<std::mutex> lk(mu);
        while (!err && applied < N) {
            if (!routed.empty()) {  // back stage of whole routed groups, up to apply_cap queries
                std::vector<size_t> handles, groups;
                size_t n = 0;
                while (!routed.empty() && (handles.empty() || n + res.groups[routed.front().group].queries.size() <= apply_cap)) {
                    n += res.groups[routed.front().group].queries.size();
                    handles.push_back(routed.front().handle);
                    groups.push_back(routed.front().group);
                    routed.pop_front();
                }
                StreamGroup b;
                b.front = Location::DF;
                for (size_t gi : groups) b.queries.insert(b.queries.end(), res.groups[gi].queries.begin(), res.groups[gi].queries.end());
                b.back_start = clk.now();
                lk.unlock();
                ops.back(handles);
                const double t = clk.now();
                lk.lock();
                b.back_end = t;
                for (size_t gi : groups) res.groups[gi].back_start = b.back_start, res.groups[gi].back_end = t;
                for (size_t q : b.queries) res.done_us[q] = t;
                applied += b.queries.size();
                res.backs.push_back(std::move(b));
                continue;
            }
            const double now = clk.now();
            if (pol.steal && ops.dense && !pol.front_dense.empty() && next < N && arrival_us[next] <= now &&
                df_busy_until >= 0) {
                const size_t first = next, e = std::max(arrived_from(first, now, pol.dense_cap ? pol.dense_cap : pol.route_cap), first + 1);
                const double n = static_cast<double>(e - first);
                const double via_df = (df_busy_until - now) + pol.front_df(n) + pol.transfer_us;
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
            // Nothing to do: wait for a routed group, or (steal) the next arrival / the DF call's end.
            if (pol.steal && next < N && arrival_us[next] > now) cv.wait_until(lk, clk.at(arrival_us[next]));
            else if (pol.steal && next < N && df_busy_until >= 0) cv.wait_until(lk, clk.at(std::max(now + 20.0, df_busy_until)));
            else cv.wait(lk, [&] { return err || !routed.empty() || (pol.steal && next < N && df_busy_until >= 0); });
        }
    } catch (...) {
        fail(std::current_exception());
    }
    df_worker.join();
    if (err) std::rethrow_exception(err);
    return res;
}

}  // namespace runtime
}  // namespace heterollm

#endif  // HETEROLLM_RUNTIME_STREAM_H_
