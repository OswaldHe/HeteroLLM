"""Dispatch strategy database (Section VI).

The explorer sweeps the input environment, finds the optimal plan at each
point and writes a database whose entries map ranges of the environment to
plans. Ranges with the same optimal plan share one entry; the boundary between
two plans along the primary key (e.g. seq_len) is located by bisection on the
cost model, so the runtime switches exactly where the optimal mapping changes.
"""
from __future__ import annotations

import itertools
import json
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .model import PlanEstimate

Oracle = Callable[[Dict[str, int]], PlanEstimate]


def _same(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _boundary(oracle: Oracle, env: Dict[str, int], key: str, lo: int, hi: int, plan_hi: dict) -> int:
    """Smallest v in (lo, hi] whose optimal plan equals plan_hi (assumes one switch in between)."""
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _same(oracle({**env, key: mid}).plan, plan_hi):
            hi = mid
        else:
            lo = mid
    return hi


def build_database(pipeline: str, system: str, oracle: Oracle, grid: Mapping[str, Sequence[int]],
                   primary: str, refine: bool = True) -> dict:
    """Sweep `grid` (primary key innermost) and merge equal plans into ranges."""
    others = [k for k in grid if k != primary]
    entries = []
    other_vals = [sorted(grid[k]) for k in others]
    for combo in itertools.product(*other_vals) if others else [()]:
        fixed = dict(zip(others, combo))
        when_fixed = {}
        for k, v in fixed.items():
            vals = sorted(grid[k])
            i = vals.index(v)
            when_fixed[k] = [0 if i == 0 else v, None if i == len(vals) - 1 else vals[i + 1]]
        xs = sorted(grid[primary])
        points = [(x, oracle({**fixed, primary: x})) for x in xs]
        start, cur = 0, points[0][1]
        for (xa, ea), (xb, eb) in zip(points, points[1:]):
            if _same(ea.plan, eb.plan):
                continue
            cut = _boundary(oracle, fixed, primary, xa, xb, eb.plan) if refine else xb
            entries.append({"when": {**when_fixed, primary: [start, cut]}, "plan": cur.plan,
                            "estimate_us": cur.total_s * 1e6, "source": _source(cur)})
            start, cur = cut, eb
        entries.append({"when": {**when_fixed, primary: [start, None]}, "plan": cur.plan,
                        "estimate_us": cur.total_s * 1e6, "source": _source(cur)})
    return {"pipeline": pipeline, "system": system, "entries": entries}


def _source(est: PlanEstimate) -> str:
    srcs = {s.source for s in est.stages.values()}
    return "profiled" if srcs == {"profiled"} else "modeled" if "profiled" not in srcs else "mixed"


def lookup(db: dict, env: Mapping[str, int]) -> Optional[dict]:
    """Same semantics as runtime::StrategyDB::lookup (first entry whose ranges contain env)."""
    for e in db["entries"]:
        if all(k in env and env[k] >= lo and (hi is None or env[k] < hi) for k, (lo, hi) in e["when"].items()):
            return e
    return None
