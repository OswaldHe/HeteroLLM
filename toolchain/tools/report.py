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
WORKLOADS = {
    "dsa": ("dsa", "d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048,indexer=fused", "seq_len",
            [8192, 32768, 131072, 524288], [4096, 8192, 16384], "decode", ["dsa.mi210.json"]),
    "lserve": ("lserve", "head_dim=128,page_size=16,top_k=64,indexer=fused", "seq_len",
               [16384, 65536, 262144, 1048576], [4096, 8192, 16384], "decode", ["lserve.mi210.json"]),
    "seer_topk": ("seer_topk", "head_dim=128,d_gate=128,block_size=64,top_k=32,indexer=fused", "seq_len",
                  [16384, 65536, 262144], [4096, 8192, 16384], "decode", ["seer_topk.mi210.json"]),
    "seer_threshold": ("seer_threshold", "head_dim=128,d_gate=128,block_size=64,threshold=0.004,indexer=fused",
                       "seq_len", [16384, 65536, 262144], [4096, 8192, 16384], "decode", ["seer_threshold.mi210.json"]),
    "bm25_rag": ("bm25_rag", "top_k=16,indexer=fused", "num_docs", [100000, 1000000, 4000000], [2000, 4000, 8000],
                 "decode", ["bm25_rag.mi210.json", "bm25_precomputed.mi210_u55c.json"]),
    "bm25_rerank": ("bm25_rerank", "top_k=32,rerank_keep=4,indexer=fused", "num_docs", [100000, 1000000],
                    [2000, 4000, 8000], "decode", ["bm25_rerank.mi210.json"]),
    "hmt": ("hmt", "d_model=4096,d_key=128,segment_len=512", "num_memories", [1024, 8192, 65536], [256, 512, 1024],
            "all", ["hmt.mi210.json"]),
    "engram": ("engram", "variant=deepseek,indexer=fused", "tokens", [16, 128, 1024], [4, 8, 16], "decode",
               ["engram.mi210.json", "engram_deepseek.mi210_u55c.json"]),
    "moe": ("moe", "resident=32", "tokens", [1, 16, 128, 512], [1, 2, 4], "all", ["moe.mi210.json", "moe.mi210_u55c.json"]),
}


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
    lines = ["| workload | size | deployed mapping | latency | energy | speedup vs GPU | energy reduction | source |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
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
            lines.append(f"| {name} | {key}={size} | {mapping(best.plan, graph)} | {best.total_s * 1e3:.3f} ms | "
                         f"{best.energy_j * 1e3:.1f} mJ | {gpu.total_s / best.total_s:.2f}x | "
                         f"{gpu.energy_j / best.energy_j if best.energy_j else float('nan'):.2f}x | {src} |")
            print(lines[-1], flush=True)
    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
