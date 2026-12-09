#!/usr/bin/env python3
"""Paper-style results from measured profiles (Table III, Fig. 8, Fig. 9).

For every workload and input size, runs the explorer on the measured
profiles (GPU, and FPGA once profiled on the board) and reports the deployed
mapping, its latency and energy, and the speedup and energy reduction over the
GPU-only mapping, as a Markdown table.

Deployable mappings only use measured kernels. With --allow-modeled, the
modeled optimum is used where FPGA kernels are not profiled yet (a
projection).

  PYTHONPATH=python HETEROLLM_HL_COUNT=build/hl_count \\
      python tools/report.py [--allow-modeled] [--only dsa,moe] [--out results.md]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "python"))
from heterollm.explorer import Explorer, Graph, ProfileDB  # noqa: E402
from heterollm.explorer.counts import CountModel  # noqa: E402
from heterollm.explorer.hardware import load_system  # noqa: E402
from heterollm.explorer.model import CostModel  # noqa: E402

MEASURED = os.path.join(HERE, "python", "heterollm", "profiles", "measured")

# name: pipeline, parameters (fused ComputeRel+Retrieval where the FPGA kernel is fused),
# env key, sizes, count samples, explorer scope, profile files (tools/gpu_profile.sh, onboard_profile.sbatch).
def _files(name, gpu=None):
    """GPU baseline, then co-simulated FPGA estimates, then on-board measurements (later files win)."""
    return [f"{gpu or name}.mi210.json", f"{name}.u55c_cosim.json", f"{name}.mi210_u55c.json"]


# name: pipeline, parameters (fused ComputeRel+Retrieval where the FPGA kernel is fused),
# env key, sizes, count samples, explorer scope, profile files (tools/gpu_profile.sh,
# tools/cosim_profile.sbatch, tools/onboard_profile.sbatch).
WORKLOADS = {
    "dsa": ("dsa", "d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048,indexer=fused", "seq_len",
            [8192, 32768, 131072, 524288], [4096, 8192, 16384], "decode", _files("dsa")),
    "lserve": ("lserve", "head_dim=128,page_size=16,top_k=64,indexer=fused", "seq_len",
               [16384, 65536, 262144, 1048576], [4096, 8192, 16384], "decode", _files("lserve")),
    "seer_topk": ("seer_topk", "head_dim=128,d_gate=128,block_size=64,top_k=32,variant=int,indexer=fused", "seq_len",
                  [16384, 65536, 262144], [4096, 8192, 16384], "decode", _files("seer_topk", gpu="seer_topk_int")),
    "seer_threshold": ("seer_threshold", "head_dim=128,d_gate=128,block_size=64,variant=int,int_threshold=2000,indexer=fused",
                       "seq_len", [16384, 65536, 262144], [4096, 8192, 16384], "decode", _files("seer_threshold", gpu="seer_threshold_int")),
    "bm25_rag": ("bm25_rag", "top_k=16,indexer=fused", "num_docs", [100000, 1000000, 4000000], [2000, 4000, 8000],
                 "decode", _files("bm25_rag")),
    "bm25_rerank": ("bm25_rerank", "top_k=32,rerank_keep=4,indexer=fused", "num_docs", [100000, 1000000],
                    [2000, 4000, 8000], "decode",
                    # same U55C stage as bm25_rag (the kernel's top-64; the pipeline keeps 32)
                    ["bm25_rerank.mi210.json", "bm25_rag.u55c_cosim.json", "bm25_rerank.u55c_cosim.json",
                     "bm25_rerank.mi210_u55c.json"]),
    "hmt": ("hmt", "d_model=4096,d_key=128,segment_len=512,indexer=fused", "num_memories", [1024, 8192, 65536],
            [256, 512, 1024], "decode", _files("hmt")),  # the memory bank grows by one memory per segment
    "engram": ("engram", "variant=deepseek,indexer=fused", "tokens", [16, 128, 1024], [4, 8, 16], "decode", _files("engram")),
    "moe": ("moe", "resident=32", "tokens", [1, 16, 128, 512], [1, 2, 4], "all", _files("moe")),
}


# Manual GPU-FPGA deployment (the paper's comparison point): the same pipeline with the
# manual kernel in the fused stage on DF, profiled under these names. DSA's manual kernel
# only supports 16 index heads, so it has no counterpart at 64.
MANUAL = {"lserve": "lserve_maxdot", "seer_topk": "seer_topk_manual", "seer_threshold": "seer_threshold_manual",
          "bm25_rag": "bm25_manual"}


def manual_estimate(graph, system, counts, files, scope, env):
    """Best plan with the fused stage on DF, costed with the manual kernel's profile (None if unprofiled)."""
    profiles = load_profiles(files)
    if not any(loc == "df" for (_, loc) in profiles.data):
        return None
    ex = Explorer(graph, system, counts, profiles, scope=scope)
    cm = ex.cost_model(env)
    best = None
    for plan in graph.enumerate_plans():
        if not all(loc == ("df" if "+" in s else "dense") for s, loc in plan["stages"].items()):
            continue
        est = cm.evaluate(plan)
        if est.feasible and (best is None or est.total_s < best.total_s):
            best = est
    return best


def load_profiles(files):
    db = ProfileDB()
    for f in files:
        path = os.path.join(MEASURED, f)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            part = ProfileDB.from_file_data(json.load(fh))
        for (stage, loc), pts in part.data.items():
            for env, sec in pts:
                db.add(stage, loc, env, sec)
        db.power.extend(part.power)
    for sysname in ("mi210_u55c", "mi210"):  # settled idle power (tools/measure_idle.py), board run first
        path = os.path.join(MEASURED, f"idle.{sysname}.json")
        if os.path.exists(path):
            with open(path) as fh:
                idle = json.load(fh)["idle_w"]
            db.set_idle({**idle, **getattr(db, "idle_w", {})})
    return db


def mapping(plan, graph):
    return " / ".join(f"{s}:{plan['stages'][s].upper()}" for s in graph.stages)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="mi210_u55c")
    ap.add_argument("--allow-modeled", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cache = os.path.join(os.path.expanduser("~"), ".cache", "heterollm", "counts")
    lines = ["| workload | size | deployed mapping | latency | energy | speedup vs GPU | energy reduction | vs manual | source |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, (pipe, params, key, sizes, samples, scope, files) in WORKLOADS.items():
        if args.only and name not in args.only.split(","):
            continue
        prm = {k: (int(v) if v.isdigit() else v) for k, v in (kv.split("=") for kv in params.split(","))}
        counts = CountModel.collect(pipe, [key], prm, {key: samples}, cache_dir=cache)
        graph = Graph(counts.template.graph)
        profiles = load_profiles(files)
        system = profiles.calibrate_power(load_system(args.system))
        ex = Explorer(graph, system, counts, profiles, scope=scope)
        for size in sizes:
            env = {key: size}
            it = ex.step(env)
            best = it.best if (args.allow_modeled or it.status == "converged" or it.best_implemented is None) \
                else it.best_implemented
            gpu = ex.cost_model(env).evaluate(graph.uniform_plan("dense"))
            src = "measured" if it.status == "converged" or best is it.best_implemented else "projected"
            man = None
            if name in MANUAL:
                gpu_file = files[0].split(".")[0]
                man = manual_estimate(graph, system, counts, _files(MANUAL[name], gpu=gpu_file), scope, env)
            vs_man = f"{man.total_s / best.total_s:.2f}x" if man else "-"
            lines.append(f"| {name} | {key}={size} | {mapping(best.plan, graph)} | {best.total_s * 1e3:.3f} ms | "
                         f"{best.energy_j * 1e3:.1f} mJ | {gpu.total_s / best.total_s:.2f}x | "
                         f"{gpu.energy_j / best.energy_j if best.energy_j else float('nan'):.2f}x | {vs_man} | {src} |")
            print(lines[-1], flush=True)
    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
