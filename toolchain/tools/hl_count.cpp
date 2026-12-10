/**
 * @file hl_count.cpp
 * @brief Performance-counting driver (Fig. 1: "Code Injection & Performance Counting").
 *
 * Links the kernel library built from sources instrumented by
 * tools/inject_counters.py, runs the functional definition of a registered
 * pipeline on synthetic inputs for one input environment, and prints a JSON
 * report with per-stage arithmetic counts (by precision), off-chip and
 * on-chip traffic, and the size of every data slot (communication volume).
 *
 *   hl_count --pipeline dsa --env seq_len=4096,batch=1 [--param top_k=2048 ...] [--seed 0]
 */
#include <iostream>
#include <sstream>
#include <string>

#include "heterollm/heterollm.h"
#include "heterollm/runtime/registry.h"

using namespace heterollm;

static void parse_kv_list(const std::string& s, std::map<std::string, std::string>& out) {
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        auto eq = item.find('=');
        if (eq == std::string::npos) throw std::invalid_argument("expected key=value, got '" + item + "'");
        out[item.substr(0, eq)] = item.substr(eq + 1);
    }
}

int main(int argc, char** argv) {
    std::string name;
    std::map<std::string, std::string> env_s, param_s;
    uint64_t seed = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
            return argv[++i];
        };
        if (a == "--pipeline") name = next();
        else if (a == "--env") parse_kv_list(next(), env_s);
        else if (a == "--param") parse_kv_list(next(), param_s);
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--list") {
            runtime::register_library();
            for (auto& n : runtime::Registry::get().names()) std::cout << n << "\n";
            return 0;
        } else {
            std::cerr << "usage: hl_count --pipeline NAME [--env k=v,...] [--param k=v,...] [--seed N] | --list\n";
            return 2;
        }
    }
    runtime::register_library();
    const auto& entry = runtime::Registry::get().at(name);
    runtime::Params params;
    for (auto& [k, v] : param_s) {
        try {
            params.num[k] = std::stod(v);
        } catch (...) {
            params.str[k] = v;
        }
    }
    runtime::Env env;
    for (auto& [k, v] : env_s) env[k] = std::stoll(v);

    Pipeline pipe = entry.make(params);
    entry.example_inputs(pipe, env, seed, params);
    pipe.apply_plan(pipe.uniform_plan(Location::HOST));

    perf::Session session;
    {
        perf::Scope scope(session);
        pipe.read_memory();
        pipe.forward();
    }

    json report;
    report["pipeline"] = name;
    report["env"] = entry.detect_env(pipe);
    report["params"] = param_s;
    report["graph"] = pipe.describe();
    report["stages"] = json::object();
    for (auto& [stage, c] : session.stages) {
        json s;
        s["calls"] = c.calls;
        s["ops"] = c.ops;
        s["sram"] = c.sram;
        s["offchip"] = json::object();
        for (auto& [slot, t] : c.offchip) s["offchip"][slot] = {{"dtype", t.dtype}, {"read", t.read}, {"write", t.write}};
        report["stages"][stage] = s;
    }
    std::cout << report.dump(1) << std::endl;
    return 0;
}
