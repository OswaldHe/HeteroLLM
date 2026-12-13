#!/usr/bin/env python3
"""Real-system profiling of a pipeline's native kernels (Section V-C).

Runs a registered pipeline under fixed plans on the installed devices and
records the median latency of every stage that executes a native kernel on a
real device, as a ProfileDB JSON for `python -m heterollm.explorer ... --profiles`.

  python tools/profile_pipeline.py --pipeline dsa --devices dense=hip \
      --param d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048 \
      --plans dense --sweep seq_len=8192,32768,131072,524288 --out measured.json

With --energy SECONDS, every (env, plan) also runs forward() back to back for
SECONDS while the board power of the GPU and FPGA is sampled (heterollm.power),
recording the average power, the busy time per location and the energy per call;
the explorer calibrates the devices' active / idle power from these records.
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import heterollm as hl  # noqa: E402
from heterollm.explorer import Graph, ProfileDB  # noqa: E402
from heterollm.explorer.__main__ import _kv, _num, _values  # noqa: E402


def _snapshot(m, out):
    """The retrieved ids (when the pipeline has them) and the outputs of the last forward()."""
    import numpy as np  # after heterollm._C: conda's libstdc++ is older than XRT's
    snap = {"output": [np.array(o, copy=True) for o in (out if isinstance(out, tuple) else (out,))]}
    try:
        ids = m.slot("ret_index")
        snap["ret_index"] = np.array(ids[0] if isinstance(ids, (list, tuple)) else ids, copy=True)
    except Exception:
        pass
    return snap


def _compare(ref, got):
    """Set overlap of the retrieved ids (per row; negatives are padding) and the outputs' largest
    error relative to the reference's largest magnitude."""
    import numpy as np
    res = {}
    if "ret_index" in ref and "ret_index" in got:
        a, b = ref["ret_index"], got["ret_index"]
        rows_a = a.reshape(-1, a.shape[-1]) if a.ndim > 1 else a.reshape(1, -1)
        rows_b = b.reshape(-1, b.shape[-1]) if b.ndim > 1 else b.reshape(1, -1)
        if rows_a.shape[0] != rows_b.shape[0]:
            res["ids_overlap"] = 0.0
        else:
            hit = tot = 0
            for ra, rb in zip(rows_a, rows_b):
                sa, sb = set(ra[ra >= 0].tolist()), set(rb[rb >= 0].tolist())
                hit += len(sa & sb)
                tot += max(len(sa), len(sb))
            res["ids_overlap"] = hit / tot if tot else 1.0
    err = 0.0
    for x, y in zip(ref["output"], got["output"]):
        if x.shape != y.shape:
            err = float("inf")
            break
        if x.size:
            xf, yf = x.astype(np.float64), y.astype(np.float64)
            fin = np.isfinite(xf)
            scale = float(np.max(np.abs(xf[fin]), initial=0.0)) or 1.0
            with np.errstate(invalid="ignore"):
                diff = np.abs(xf - yf)
            diff[(xf == yf) | (np.isnan(xf) & np.isnan(yf))] = 0.0
            # NaN where the reference has a value (e.g. a poisoned output buffer the kernel never
            # wrote) is an infinite error: max() with a NaN keeps its other argument
            m = float(np.max(diff))
            err = max(err, m / scale if np.isfinite(m) else float("inf"))
    res["output_rel_err"] = err
    return res


def _df_on_host(g, plan):
    """The plan with its FPGA (df) stages on the host: the FPGA stages get the same inputs as in the
    plan (e.g. a key index the GPU prepared), so comparing the two isolates the FPGA kernels from
    the other devices' own differences to the functional definitions."""
    stages = {s: "host" if loc == "df" else loc for s, loc in plan["stages"].items()}
    data = {d: "host" if loc == "df" else loc for d, loc in plan.get("data", {}).items()}
    return g.with_transfers({"stages": stages, "data": data})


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
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed warm-up rounds (0 for RTL co-simulation: nothing to warm, each call is minutes)")
    ap.add_argument("--warmup-seconds", type=float, default=0.25,
                    help="then forward() back to back for this long right before the timed runs (with --warmup > 0): "
                         "the host's cores ramp their clocks over tens of ms (schedutil), and a small FPGA transfer "
                         "takes ~25-35 us instead of ~14 until they have, as in continuous decoding they would")
    ap.add_argument("--memory-repeat", type=int, default=None,
                    help="timed read_memory() runs (default: --repeat); 1 for slow host-side index builds")
    ap.add_argument("--energy", type=float, default=0.0,
                    help="seconds of back-to-back forward() per (env, plan) with power sampling (0: off)")
    ap.add_argument("--check", action="store_true",
                    help="run every sweep point once on the host (the functional definitions) and compare each "
                         "plan's retrieved ids and outputs with it; a plan with FPGA stages is also compared with "
                         "itself with those stages on the host, which decides the check (the GPU stages' own "
                         "differences to the definitions show in the first comparison, as for GPU-only plans)")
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
    checks, e2e = [], []  # kept from earlier runs into the same file, replaced per (env, plan)
    if os.path.exists(args.out):
        with open(args.out) as f:
            prev = json.load(f)
        db = ProfileDB.from_file_data(prev)
        checks, e2e = list(prev.get("checks", [])), list(prev.get("e2e", []))
    meter, idle = None, {}
    if args.energy > 0:
        meter = hl.power_meter()
        if not meter.sources:
            print("--energy: no power telemetry for the installed devices; skipped")
            meter = None
        else:
            idle = meter.idle(2.0)
            print("idle power: " + ", ".join(f"{l}={w:.1f}W" for l, w in idle.items()))
    for v in _values(spec.replace(",", "|")) if ":" not in spec else _values(spec):
        env = {key: v, **{k: int(x) for k, x in _kv(args.env).items()}}
        m.example_inputs(seed=1, **env)
        ref = None
        if args.check:
            unfused = next((p for p in plans if not any("+" in s for s in p["stages"])), None)
            if unfused is None:
                unfused = g.uniform_plan("dense")
            m.set_plan({"stages": {s: "host" for s in unfused["stages"]},
                        "data": {d: "host" for d in unfused.get("data", {})}})
            m.read_memory()
            ref = _snapshot(m, m.forward())
        for plan in plans:
            df_ref = None
            if ref is not None and "df" in plan["stages"].values():
                m.set_plan(_df_on_host(g, plan))
                m.read_memory()
                df_ref = _snapshot(m, m.forward())
            m.set_plan(plan)
            samples = {}
            out = None
            totals = []  # the pipeline's own forward time (stages + transfers, no Python or output readback)
            for i in range(args.warmup + args.repeat):
                stats = []
                if i < args.warmup or i - args.warmup < mem_repeat:
                    stats.append(m.read_memory())
                    # settle: DF wrappers pack the new memory version outside the timed forward
                    # (an RTL co-simulated kernel is simulated once here; repeats reuse it)
                    m.forward()
                if i == args.warmup and args.warmup > 0 and args.warmup_seconds > 0:
                    # steady state, right before the first timed forward (no host work in between)
                    end = time.perf_counter() + args.warmup_seconds
                    while time.perf_counter() < end:
                        m.forward()
                out = m.forward()
                stats.append(m.last_stats)
                if i < args.warmup:
                    continue  # warm-up (allocations, weight upload, device caches, bitstream load)
                if "total_us" in m.last_stats:
                    totals.append(m.last_stats["total_us"])
                for st in stats:
                    for s, us in st["stage_us"].items():
                        samples.setdefault(s, []).append(us)
            med = {s: statistics.median(v) for s, v in samples.items()}
            db.add_run(m.env(), m.plan, {"stage_us": med}, native)
            print(f"{system} {env} {plan['stages']}: " + ", ".join(f"{s}={us:.1f}us" for s, us in med.items()) +
                  (f"; forward {statistics.median(totals):.1f}us" if totals else ""))
            if totals:
                e2e[:] = [r for r in e2e if (r["env"], r["stages"]) != (m.env(), dict(m.plan["stages"]))]
                e2e.append({"env": m.env(), "stages": dict(m.plan["stages"]), "forward_us": statistics.median(totals)})
            if ref is not None:
                got = _snapshot(m, out)
                c = _compare(ref, got)
                passes = lambda r: r.get("ids_overlap", 1.0) >= 0.99 and r["output_rel_err"] <= 1e-2
                line = "  check vs the functional definitions: " + ", ".join(f"{k}={v:.4g}" for k, v in c.items())
                if df_ref is not None:
                    d = _compare(df_ref, got)
                    ok = passes(d)
                    line += "; FPGA stages vs the host: " + ", ".join(f"{k}={v:.4g}" for k, v in d.items())
                    c.update({f"fpga_{k}": v for k, v in d.items()})
                else:
                    ok = passes(c)
                print(line + ("" if ok else "  CHECK FAILED"))
                checks[:] = [r for r in checks if (r["env"], r["stages"]) != (m.env(), dict(m.plan["stages"]))]
                checks.append({"env": m.env(), "stages": dict(m.plan["stages"]), **c, "ok": ok})
            if meter:
                fwd = {s: us for s, us in m.last_stats["stage_us"].items()}
                busy = {}
                for s in fwd:
                    busy[m.plan["stages"][s]] = busy.get(m.plan["stages"][s], 0.0) + med.get(s, fwd[s]) * 1e-6
                n, elapsed, avg = meter.measure(m.forward, args.energy)
                t = elapsed / n
                db.power[:] = [r for r in db.power if (r["env"], r["stages"]) != (m.env(), dict(m.plan["stages"]))]
                db.power.append({"env": m.env(), "stages": dict(m.plan["stages"]), "forward_s": t, "busy_s": busy,
                                 "power_w": avg, "idle_w": idle, "energy_j": {l: w * t for l, w in avg.items()}})
                print("  energy/call: " + ", ".join(f"{l}={w:.1f}W x {t * 1e3:.3f}ms = {w * t * 1e3:.3f}mJ"
                                                    for l, w in avg.items()))
    with open(args.out, "w") as f:
        json.dump({"pipeline": args.pipeline, "system": system, "params": params,
                   "measurements": db.to_json(), "energy": db.power, "checks": checks,
                   "e2e": e2e}, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
