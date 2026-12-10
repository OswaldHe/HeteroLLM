"""Command line interface of the HeteroLLM explorer.

  python -m heterollm.explorer profiles
  python -m heterollm.explorer count    --pipeline dsa --env seq_len=16384 --param top_k=2048
  python -m heterollm.explorer explore  --pipeline dsa --system mi210_u55c --env seq_len=65536 [--profiles p.json]
  python -m heterollm.explorer strategy --pipeline dsa --system mi210_u55c --sweep seq_len=4096:1048576:x2 \
                                        [--grid batch=1,4,32] --out dsa.mi210_u55c.json
  python -m heterollm.explorer project  --pipeline dsa --systems rubin_groq3x8,trn2x16_wse3 \
                                        --sweep seq_len=262144,524288,1048576
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

from .counts import CountModel, run_hl_count
from .graph import Graph
from .hardware import list_profiles, load_system
from .model import CostModel
from .refine import Explorer, ProfileDB
from .search import exhaustive
from .strategy import build_database


def _kv(s: str) -> Dict[str, str]:
    out = {}
    for item in filter(None, (s or "").split(",")):
        k, v = item.split("=", 1)
        out[k] = v
    return out


def _num(v: str):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _values(spec: str) -> List[int]:
    """'4096:1048576:x2' (geometric), '0:100:+10' (arithmetic) or '1,2,4'."""
    if ":" in spec:
        lo, hi, step = spec.split(":")
        lo, hi = int(lo), int(hi)
        out, x = [], lo
        while x <= hi:
            out.append(x)
            x = x * int(step[1:]) if step.startswith("x") else x + int(step.lstrip("+"))
        return out
    return [int(v) for v in spec.split("|")] if "|" in spec else [int(spec)]


def _axes(specs: List[str]) -> Dict[str, List[int]]:
    axes = {}
    for spec in specs or []:
        k, v = spec.split("=", 1)
        axes[k] = _values(v.replace(",", "|")) if ":" not in v else _values(v)
    return axes


def _counts(args, keys) -> CountModel:
    samples = {k: [int(x) for x in v.split("|")] for k, v in _kv(args.samples.replace(";", ",")).items()} \
        if args.samples else None
    params = {k: _num(v) for k, v in _kv(args.param).items()}
    cache = args.cache or os.path.join(os.path.expanduser("~"), ".cache", "heterollm", "counts")
    return CountModel.collect(args.pipeline, keys, params, samples, cache_dir=cache)


def cmd_profiles(args):
    for kind in ("devices", "interconnects", "systems"):
        print(f"{kind}: {', '.join(list_profiles(kind))}")


def cmd_count(args):
    env = {k: int(v) for k, v in _kv(args.env).items()}
    rep = run_hl_count(args.pipeline, env, {k: _num(v) for k, v in _kv(args.param).items()})
    print(json.dumps({"env": rep["env"], "stages": rep["stages"],
                      "slots": {s["name"]: s["bytes"] for s in rep["graph"]["slots"]}}, indent=1))


def _explorer(args, keys) -> Explorer:
    counts = _counts(args, keys)
    graph = Graph(counts.template.graph)
    profiles = ProfileDB()
    if args.profiles:
        with open(args.profiles) as f:
            data = json.load(f)
        profiles = ProfileDB.from_file_data(data)
    system = profiles.calibrate_power(load_system(args.system))
    return Explorer(graph, system, counts, profiles, scope=args.scope, margin=args.margin)


def cmd_explore(args):
    env = {k: int(v) for k, v in _kv(args.env).items()}
    ex = _explorer(args, list(env))
    it = ex.step(env)
    print(f"pipeline {args.pipeline} on {args.system} at {env} (scope={args.scope})")
    print(it.report(ex.graph))
    if it.best is not None and it.best.energy_j > 0:
        print(f"estimated energy per call of the best mapping: {it.best.energy_j * 1e3:.3f} mJ")
    for r in it.recommendations:
        print("\n" + r.template)
    for f in it.fusions:
        print("\n" + f.template)


def cmd_strategy(args):
    sweep = _axes([args.sweep])
    grid = {**sweep, **_axes(args.grid or [])}
    primary = next(iter(sweep))
    ex = _explorer(args, list(grid))
    cache = {}

    def oracle(env):
        # Deployable strategies only use implemented (profiled) kernels; without any
        # profiles, or with --allow-modeled, the modeled optimum is used (projection).
        key = tuple(sorted(env.items()))
        if key not in cache:
            it = ex.step(env)
            modeled_ok = args.allow_modeled or not ex.profiles.data
            cache[key] = it.best if (modeled_ok or it.status == "converged" or it.best_implemented is None) \
                else it.best_implemented
        return cache[key]

    db = build_database(args.pipeline, args.system, oracle, grid, primary)
    text = json.dumps(db, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
        print(f"wrote {len(db['entries'])} entries to {args.out}")
    else:
        print(text)


def cmd_project(args):
    sweep = _axes([args.sweep])
    key = next(iter(sweep))
    counts = _counts(args, [key])
    graph = Graph(counts.template.graph)
    header = f"{'system':<22}{'mapping (' + ', '.join(graph.stages) + ')':<60}" + "".join(
        f"{f'{key}={v}':>18}" for v in sweep[key])
    print(header)
    for name in args.systems.split(","):
        system = load_system(name)
        speedups, mappings = [], []
        for v in sweep[key]:
            model = CostModel(graph, system, counts, {key: v}, scope=args.scope)
            best = exhaustive(graph, model).best
            dense = model.evaluate(graph.uniform_plan("dense"))
            speedups.append(dense.total_s / best.total_s if best else float("nan"))
            mappings.append("/".join(best.plan["stages"][s].upper() for s in graph.stages) if best else "-")
        mapping = mappings[0] if len(set(mappings)) == 1 else " | ".join(mappings)
        print(f"{name:<22}{mapping:<60}" + "".join(f"{s:>17.2f}x" for s in speedups))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m heterollm.explorer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, system=True):
        sp.add_argument("--pipeline", required=True)
        sp.add_argument("--param", default="", help="pipeline parameters k=v,...")
        sp.add_argument("--samples", default="", help="count samples, e.g. 'seq_len=8192|16384|24576;batch=1|2'")
        sp.add_argument("--scope", default="all", choices=["all", "decode"])
        sp.add_argument("--cache", default=None, help="count cache directory")
        if system:
            sp.add_argument("--system", required=True)
            sp.add_argument("--profiles", default=None, help="measured stage latencies (ProfileDB JSON)")
            sp.add_argument("--margin", type=float, default=0.05)

    sp = sub.add_parser("profiles"); sp.set_defaults(fn=cmd_profiles)
    sp = sub.add_parser("count"); sp.add_argument("--pipeline", required=True); sp.add_argument("--env", default="")
    sp.add_argument("--param", default=""); sp.set_defaults(fn=cmd_count)
    sp = sub.add_parser("explore"); common(sp); sp.add_argument("--env", required=True); sp.set_defaults(fn=cmd_explore)
    sp = sub.add_parser("strategy"); common(sp); sp.add_argument("--sweep", required=True)
    sp.add_argument("--grid", action="append"); sp.add_argument("--out")
    sp.add_argument("--allow-modeled", action="store_true", help="also use mappings whose kernels are not profiled yet")
    sp.set_defaults(fn=cmd_strategy)
    sp = sub.add_parser("project"); common(sp, system=False); sp.add_argument("--systems", required=True)
    sp.add_argument("--sweep", required=True); sp.set_defaults(fn=cmd_project)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
