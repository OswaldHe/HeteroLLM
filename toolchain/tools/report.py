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
import dataclasses
import math
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "python"))
from heterollm.explorer import Explorer, Graph, ProfileDB  # noqa: E402
from heterollm.explorer.counts import CountModel  # noqa: E402
from heterollm.explorer.hardware import Interconnect, Link, load_system  # noqa: E402
from heterollm.explorer.model import CostModel  # noqa: E402

MEASURED = os.path.join(HERE, "python", "heterollm", "profiles", "measured")

# name: pipeline, parameters (fused ComputeRel+Retrieval where the FPGA kernel is fused),
# env key, sizes, count samples, explorer scope, profile files (tools/gpu_profile.sh, onboard_profile.sbatch).
def _files(name, gpu=None):
    """GPU baseline, then co-simulated FPGA estimates, then on-board measurements: a later file
    replaces all of a stage's points on a device (the board's GPU-only stages do not replace the
    recorded GPU baseline)."""
    return [f"{gpu or name}.mi210.json", f"{name}.u55c_cosim.json", f"{name}.mi210_u55c.json"]


# name: pipeline, parameters (fused ComputeRel+Retrieval where the FPGA kernel is fused),
# env key, sizes, count samples, explorer scope, profile files (tools/gpu_profile.sh,
# tools/cosim_profile.sbatch, tools/onboard_profile.sbatch).
WORKLOADS = {
    "dsa": ("dsa", "d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048,indexer=fused", "seq_len",
            [8192, 32768, 131072, 524288], [4096, 8192, 16384], "decode", _files("dsa")),
    "lserve": ("lserve", "head_dim=128,page_size=16,top_k=64,indexer=fused", "seq_len",
               [16384, 65536, 262144, 1048576], [4096, 8192, 16384], "decode", _files("lserve")),
    # int8 indexer variants (FPGA kernels indexer_hl8 / lserve_bound8), against the recorded GPU baseline
    "dsa_int8": ("dsa", "d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048,precision=int8,indexer=fused",
                 "seq_len", [8192, 32768, 131072, 524288], [4096, 8192, 16384], "decode", _files("dsa_int8", gpu="dsa")),
    "lserve_int8": ("lserve", "head_dim=128,page_size=16,top_k=64,precision=int8,indexer=fused", "seq_len",
                    [16384, 65536, 262144, 1048576], [4096, 8192, 16384], "decode", _files("lserve_int8", gpu="lserve")),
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
    # router + grouped top-k on the FPGA (kernels/moe/moe_router.h), expert FFNs on the GPU
    "moe": ("moe", "resident=32,indexer=fused", "tokens", [1, 16, 128, 512], [1, 2, 4], "decode", _files("moe")),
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
    ex = Explorer(graph, staged(system, profiles), counts, profiles, scope=scope)
    cm = ex.cost_model(env)
    best = None
    for plan in graph.enumerate_plans():
        if not all(loc == ("df" if "+" in s else "dense") for s, loc in plan["stages"].items()):
            continue
        est = cm.evaluate(plan)
        if est.feasible and (best is None or est.total_s < best.total_s):
            best = est
    return best


# FPGA kernels that do not work on the board: their DF points (co-simulated or measured) do not
# count. Found with poisoned output buffers (HETEROLLM_XRT_POISON) and profile_pipeline --check.
BROKEN_ON_BOARD = {
    "dsa": "the int16 64-head indexer hangs on the board (6 channels: RTL deadlock; 4 channels: every build)",
    "dsa_manual16": "the manual DSA kernel returns wrong ids (overlap 0)",
    "lserve_maxdot": "the manual LServe-long kernel returns wrong ids",
    "seer_topk_manual": "the manual Seer top-k kernel returns no ids at 65536 and 262144 tokens (--check)",
}


def load_profiles(files):
    db = ProfileDB()
    db.board_df = False  # FPGA points measured on the board (their DMA to host memory included)
    for f in files:
        path = os.path.join(MEASURED, f)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            raw = json.load(fh)
        part = ProfileDB.from_file_data(raw)
        board = f.endswith(".mi210_u55c.json")
        broken = f.split(".")[0] in BROKEN_ON_BOARD
        # sweep points whose GPU-FPGA run did not match the functional definitions (--check)
        failed = [c["env"] for c in raw.get("checks", []) if not c.get("ok", True)]
        for (stage, loc), pts in part.data.items():
            if loc == "df" and broken:
                continue
            if board and loc == "dense" and (stage, loc) in db.data:
                continue  # the GPU baseline stays as recorded
            db.data.pop((stage, loc), None)  # a later source (board over co-simulation) replaces a stage's points
            for env, sec in pts:
                if loc == "df" and any(all(env.get(k) == v for k, v in e.items()) for e in failed):
                    continue
                db.add(stage, loc, env, sec)
                db.board_df |= board and loc == "df"
        db.power.extend(part.power)
    for sysname in ("mi210_u55c", "mi210"):  # settled idle power (tools/measure_idle.py), board run first
        path = os.path.join(MEASURED, f"idle.{sysname}.json")
        if os.path.exists(path):
            with open(path) as fh:
                idle = json.load(fh)["idle_w"]
            db.set_idle({**idle, **getattr(db, "idle_w", {})})
    return db


def p2p_direct():
    """Whether the board moved GPU<->FPGA data peer to peer (tests/hw/test_p2p_hw.cpp's profile)."""
    path = os.path.join(MEASURED, "p2p.mi210_u55c.json")
    if not os.path.exists(path):
        return True
    with open(path) as fh:
        return all(r.get("direct", True) for r in json.load(fh))


# GPU<->host copy in a plan whose FPGA stages were measured on the board without P2P: 25 GB/s
# and 5 us per transfer, fitted to the board's end-to-end forward times of the GPU-FPGA plans
# (stage sums plus transfers: Engram's 2.6 / 21 MB projections, the small queries and ids).
STAGED_LINK = Link.constant(25e9, 5e-6)


def staged(system, profiles):
    """With P2P disabled in the board's shell, an FPGA stage measured on the board moves its own
    inputs and outputs between FPGA HBM and host memory by DMA, inside its measured time, so the
    GPU<->FPGA transfer left in the plan is a copy between host memory and the GPU (Engram's
    1024-token projections, 20 MB: about 0.85 ms on the board, against 4.3 ms on the P2P link)."""
    if p2p_direct() or not profiles.board_df:
        return system
    ic = system.interconnect
    links = {**ic.links, ("dense", "df"): STAGED_LINK, ("df", "dense"): STAGED_LINK}
    return dataclasses.replace(system, interconnect=Interconnect(ic.name + "+host_staged", links, ic.source))


def mapping(plan, graph):
    return " / ".join(f"{s}:{plan['stages'][s].upper()}" for s in graph.stages)


# The paper's end-to-end claims (Sec. VII): geomean speedup over GPU-only per category,
# and the context length from which GPU-only is the better deployment.
# (workloads, geomean speedup, geomean energy reduction); MemAgent (recurrent) is out of scope (user, 2026-12-10).
CATEGORIES = {"RAG": (["bm25_rag", "bm25_rerank"], 1.23, 1.17),
              "sparse attention": (["dsa", "lserve", "seer_topk", "seer_threshold"], 1.13, 1.27),
              "recurrent memory": (["hmt"], 1.66, 2.70)}
CROSSOVER = {"dsa": 524288, "lserve": 1048576}  # GPU-only at and beyond


# Variants of a workload: a claim counts the best deployment per size (int8 indexers allowed).
VARIANTS = {"dsa": ("dsa", "dsa_int8"), "lserve": ("lserve", "lserve_int8")}


def best_variants(results):
    best = {}
    for r in results:
        base = next((b for b, vs in VARIANTS.items() if r[0] in vs), r[0])
        key = (base, r[1])
        if key not in best or r[2] > best[key][2]:
            best[key] = (base,) + tuple(r[1:])
    return list(best.values())


def stream_table(name="moe"):
    """Token-stream runs on the board (tools/hl_stream: tokens of independent requests arriving
    over time). GPU-only continuous batching with the recorded expert FFN, against HeteroLLM's
    dynamic policy (FPGA router concurrent with the GPU FFNs) with the recorded FFN and with the
    expert-grouped FFN; GPU-only with the grouped FFN is an ablation."""
    path = os.path.join(MEASURED, f"{name}_stream.mi210_u55c.json")
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        runs = json.load(fh)["runs"]
    cols = [("dense_only", "GPU-only"), ("dynamic", "dynamic"), ("dynamic+grouped+cap64", "dynamic + grouped FFN"),
            ("dense_only+grouped", "GPU-only + grouped FFN (ablation)")]
    out = ["", f"{name} token stream (board): makespan / mean token latency",
           "| tokens | arrival | " + " | ".join(c for _, c in cols) + " | speedup (grouped) | latency reduction (grouped) | checked |",
           "| --- | --- | " + " | ".join("---" for _ in cols) + " | --- | --- | --- |"]
    for run in runs:
        for sc in run["scenarios"]:
            r = {x["policy"]: x for x in sc["results"]}
            if "dense_only" not in r:
                continue
            fmt = lambda x: f"{x['makespan_us'] / 1e3:.2f} / {x['mean_latency_us'] / 1e3:.2f} ms" if x else "-"
            g, d = r["dense_only"], r.get("dynamic+grouped+cap64") or r.get("dynamic")
            ok = all(x.get("ok") for x in sc["results"])
            out.append(f"| {run['tokens']} | {sc['arrival']} | " + " | ".join(fmt(r.get(k)) for k, _ in cols) +
                       f" | {g['makespan_us'] / d['makespan_us']:.2f}x | {g['mean_latency_us'] / d['mean_latency_us']:.2f}x | "
                       f"{'ok' if ok else 'FAILED'} |")
    return out


def reuse_table(name="moe_locality"):
    """Token-stream runs with request locality (hl_stream --requests / --locality): the dynamic
    policy with the grouped FFN in routing order and with expert-aware groups (reuse: the oldest
    token with the tokens sharing its experts, then the experts most tokens share; tokens whose
    experts the group loads anyway ride along), with the expert weight reads of their FFN calls."""
    path = os.path.join(MEASURED, f"{name}_stream.mi210_u55c.json")
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        runs = json.load(fh)["runs"]
    cols = [("dense_only", "GPU-only"), ("dense_only+grouped", "GPU-only + grouped FFN"),
            ("dynamic+grouped+cap64", "dynamic + grouped FFN"), ("dynamic+grouped+reuse+cap64", "+ expert-aware groups")]
    out = ["", f"{name} token stream (board, {runs[0].get('requests', '?')} requests, locality {runs[0].get('locality', '?')}): "
           "makespan / mean token latency (expert weight reads)",
           "| tokens | arrival | " + " | ".join(c for _, c in cols) + " | checked |",
           "| --- | --- | " + " | ".join("---" for _ in cols) + " | --- |"]
    for run in runs:
        for sc in run["scenarios"]:
            r = {x["policy"]: x for x in sc["results"]}
            fmt = lambda x: (f"{x['makespan_us'] / 1e3:.2f} / {x['mean_latency_us'] / 1e3:.2f} ms"
                             + (f" ({x['expert_reads']})" if x.get("back_ffn") == "grouped" else "")) if x else "-"
            ok = all(x.get("ok") for x in sc["results"])
            out.append(f"| {run['tokens']} | {sc['arrival']} | " + " | ".join(fmt(r.get(k)) for k, _ in cols) +
                       f" | {'ok' if ok else 'FAILED'} |")
    return out


def split_stream_table(name="moe_split"):
    """Token-stream runs with the U55C's grouped expert FFN (hl_stream --ffn-bitstream; the router on
    the GPU): GPU-only continuous batching with the recorded expert FFN, against each group's FFNs
    split between the GPU's grouped kernel and the U55C's; GPU-only with the grouped FFN is an ablation."""
    path = os.path.join(MEASURED, f"{name}_stream.mi210_u55c.json")
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        runs = json.load(fh)["runs"]
    cols = [("dense_only", "GPU-only"), ("dense_only+grouped", "GPU-only + grouped FFN (ablation)"),
            ("dense_only+split", "HeteroLLM: grouped FFN + U55C share")]
    out = ["", f"{name} token stream (board): makespan / mean token latency",
           "| tokens | arrival | " + " | ".join(c for _, c in cols) + " | speedup | latency reduction | vs grouped | checked |",
           "| --- | --- | " + " | ".join("---" for _ in cols) + " | --- | --- | --- | --- |"]
    for run in runs:
        for sc in run["scenarios"]:
            r = {x["policy"]: x for x in sc["results"]}
            if not all(k in r for k, _ in cols):
                continue
            fmt = lambda x: f"{x['makespan_us'] / 1e3:.2f} / {x['mean_latency_us'] / 1e3:.2f} ms"
            g, q, h = r["dense_only"], r["dense_only+grouped"], r["dense_only+split"]
            ok = all(x.get("ok") for x in sc["results"])
            out.append(f"| {run['tokens']} | {sc['arrival']} | " + " | ".join(fmt(r[k]) for k, _ in cols) +
                       f" | {g['makespan_us'] / h['makespan_us']:.2f}x | {g['mean_latency_us'] / h['mean_latency_us']:.2f}x | "
                       f"{q['makespan_us'] / h['makespan_us']:.2f}x / {q['mean_latency_us'] / h['mean_latency_us']:.2f}x | "
                       f"{'ok' if ok else 'FAILED'} |")
    return out


def split_table(name="moe"):
    """One decode step of many tokens on the board (32 resident experts, router on the GPU): GPU-only
    with the recorded expert FFN, against HeteroLLM's expert-split FFN (the GPU's grouped kernel for
    most experts and the U55C's grouped kernel, kernels/moe/moe_gffn.h, for the rest, concurrently);
    GPU-only with the grouped FFN is an ablation. Times are back-to-back forward() calls; energy is
    both boards' measured power over them (the GPU-only baseline adds the FPGA's idle power)."""
    paths = {k: os.path.join(MEASURED, f"{name}{k}.mi210_u55c.json") for k in ("_split", "_grouped")}
    base = os.path.join(MEASURED, f"{name}.mi210.json")
    if not all(os.path.exists(p) for p in list(paths.values()) + [base]):
        return []
    idle_df = 0.0
    idle = os.path.join(MEASURED, "idle.mi210_u55c.json")
    if os.path.exists(idle):
        with open(idle) as fh:
            idle_df = json.load(fh)["idle_w"].get("df", 0.0)

    def runs(path, extra_idle=0.0):
        with open(path) as fh:
            raw = json.load(fh)
        ok = {json.dumps(c["env"], sort_keys=True): c.get("ok", True) for c in raw.get("checks", [])}
        out = {}
        for r in raw["energy"]:
            if any(loc != "dense" for loc in r["stages"].values()):
                continue
            e = sum(r["energy_j"].values()) + extra_idle * r["forward_s"]
            out[r["env"]["tokens"]] = (r["forward_s"], e, ok.get(json.dumps(r["env"], sort_keys=True), True))
        return out

    gpu, split, grouped = runs(base, idle_df), runs(paths["_split"]), runs(paths["_grouped"])
    out = ["", f"{name} decode step with the expert-split FFN (board, 32 resident experts): latency / energy",
           "| tokens | GPU-only | GPU-only + grouped FFN (ablation) | HeteroLLM: grouped FFN + U55C share | speedup | "
           "vs grouped | energy reduction | checked |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for tok in sorted(split):
        if tok not in gpu or tok not in grouped:
            continue
        (tg, eg), (tq, eq), (ts, es) = gpu[tok][:2], grouped[tok][:2], split[tok][:2]
        fmt = lambda t, e: f"{t * 1e3:.2f} ms / {e * 1e3:.0f} mJ"
        out.append(f"| {tok} | {fmt(tg, eg)} | {fmt(tq, eq)} | {fmt(ts, es)} | {tg / ts:.2f}x | {tq / ts:.2f}x | "
                   f"{eg / es:.2f}x | {'ok' if split[tok][2] and grouped[tok][2] else 'FAILED'} |")
    return out


def claims(results):
    out = ["", "| claim | paper | here | holds |", "| --- | --- | --- | --- |"]
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
    results = best_variants(results)
    for cat, (names, paper_sp, paper_en) in CATEGORIES.items():
        rs = [r for r in results if r[0] in names]
        if not rs:
            continue
        for what, i, paper in (("speedup", 2, paper_sp), ("energy reduction", 3, paper_en)):
            g = gm([r[i] for r in rs])
            out.append(f"| {cat} geomean {what} ({len(rs)} points) | {paper:.2f}x | {g:.2f}x | {'yes' if g >= paper else 'no'} |")
    # Not comparable: the manual BM25 kernel scores only postings whose token id matches the
    # document id mod 16, without length normalization (rag.h, variant=manual), and the manual
    # LServe-long kernel (indexer_lserve_long_v2.xclbin) returns wrong ids on the board.
    excluded = ("bm25_rag", "bm25_rerank", "lserve", "lserve_int8")
    man = [r[5] for r in results if r[5] and r[0] not in excluded]
    if man:
        g = gm(man)
        out.append(f"| at least the manual GPU-FPGA deployment ({len(man)} points; without BM25 and LServe, whose "
                   f"manual kernels are not comparable) | 1.03x | {g:.2f}x | {'yes' if g >= 1.0 else 'no'} |")
    for name, cross in CROSSOVER.items():
        rs = [r for r in results if r[0] == name]
        if rs:
            below = all(r[2] > 1.0 for r in rs if r[1] < cross)
            beyond = [f"{r[2]:.2f}x" for r in rs if r[1] >= cross]
            out.append(f"| {name}: GPU-FPGA faster below {cross} | yes | {'yes' if below else 'no'}"
                       f" (at/after: {', '.join(beyond) or '-'}) | {'yes' if below else 'no'} |")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="mi210_u55c")
    ap.add_argument("--allow-modeled", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cache = os.path.join(os.path.expanduser("~"), ".cache", "heterollm", "counts")
    results = []  # (workload, size, speedup, energy reduction, FPGA in the deployed plan, vs manual)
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
        system = staged(system, profiles)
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
            results.append((name, size, gpu.total_s / best.total_s, gpu.energy_j / best.energy_j if best.energy_j else float("nan"),
                            any(loc == "df" for loc in best.plan["stages"].values()), man.total_s / best.total_s if man else None))
    lines += claims(results)
    if not args.only or "moe" in args.only.split(","):
        st = split_table("moe") + stream_table("moe") + split_stream_table("moe_split") + reuse_table("moe_locality")
        print("\n".join(st))
        lines += st
    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
