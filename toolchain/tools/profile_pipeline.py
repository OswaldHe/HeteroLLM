#!/usr/bin/env python3
"""Real-system profiling of a pipeline's native kernels (Section V-C).

Runs a registered pipeline under fixed plans on the installed devices and
records the median latency of every stage that executes a native kernel on a
real device, as a ProfileDB JSON for `python -m heterollm.explorer ... --profiles`.

  python tools/profile_pipeline.py --pipeline dsa --devices dense=hip \
      --param d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048 \
      --plans dense --sweep seq_len=8192,32768,131072,524288 --out measured.json
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import heterollm as hl  # noqa: E402
from heterollm.explorer import Graph, ProfileDB  # noqa: E402
from heterollm.explorer.__main__ import _kv, _num, _values  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--param", default="")
    ap.add_argument("--devices", default="dense=hip", help="init_devices kwargs, e.g. dense=hip,df=tapa,bitstream=x.xclbin")
    ap.add_argument("--plans", default="dense",
                    help="';'-separated: dense | df | map:<stage>=<loc>,... (transfers added) | plan.json")
    ap.add_argument("--sweep", required=True, help="key=v1,v2,... (other env keys: --env)")
    ap.add_argument("--env", default="")
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--memory-repeat", type=int, default=None,
                    help="timed read_memory() runs (default: --repeat); 1 for slow host-side index builds")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    params = {k: _num(v) for k, v in _kv(args.param).items()}
    m = hl.load(args.pipeline, strategy=None, devices=_kv(args.devices), **params)
    g = Graph(m.describe())
    system = hl.system_signature()
    native = {s: g.native(s) for s in g.stages}
    plans = []
    for p in args.plans.split(";"):
        if p in ("dense", "df"):
            plans.append(g.uniform_plan(p))
        elif p.startswith("map:"):
            stages = {k: v for k, v in (kv.split("=") for kv in p[4:].split(","))}
            data = {s: stages[g.slots[s].consumers[0]] for s in g.placed_slots if g.slots[s].external}
            plans.append(g.with_transfers({"stages": stages, "data": data}))
        else:
            with open(p) as f:
                plans.append(json.load(f))
    mem_repeat = args.repeat if args.memory_repeat is None else args.memory_repeat
    key, spec = args.sweep.split("=", 1)
    db = ProfileDB()
    if os.path.exists(args.out):
        with open(args.out) as f:
            db = ProfileDB.from_json(json.load(f)["measurements"])
    for v in _values(spec.replace(",", "|")) if ":" not in spec else _values(spec):
        env = {key: v, **{k: int(x) for k, x in _kv(args.env).items()}}
        m.example_inputs(seed=1, **env)
        for plan in plans:
            m.set_plan(plan)
            samples = {}
            for i in range(args.repeat + 1):
                stats = []
                if i <= mem_repeat:
                    stats.append(m.read_memory())
                m.forward()
                stats.append(m.last_stats)
                if i == 0:
                    continue  # warm-up (allocations, weight upload, device caches, bitstream load)
                for st in stats:
                    for s, us in st["stage_us"].items():
                        samples.setdefault(s, []).append(us)
            med = {s: statistics.median(v) for s, v in samples.items()}
            db.add_run(m.env(), m.plan, {"stage_us": med}, native)
            print(f"{system} {env} {plan['stages']}: " + ", ".join(f"{s}={us:.1f}us" for s, us in med.items()))
    with open(args.out, "w") as f:
        json.dump({"pipeline": args.pipeline, "system": system, "params": params,
                   "measurements": db.to_json()}, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
