"""Exhaustive search and MILP formulation of the mapping problem (Eq. 3).

    min_{delta, C, l_i, l_m, l_o} T   s.t.  sum_d delta_s^d = 1,  location constraints.

`exhaustive` enumerates every plan that passes location checking (the design
space is pruned slot by slot) and evaluates Eq. 2 for each. When custom stages
make the space grow exponentially, `milp` solves the same problem as a
mixed-integer linear program (scipy.optimize.milp/HiGHS): binary stage
placements x[s,d], external/output placements y[v,d], residencies r[v,d] and
transfer indicators t[v,d] >= r[v,d] - src[v,d]. Its stage costs use each
stage's own persistent inputs for on-chip residency (exhaustive search shares
SRAM between all persistent data of a plan).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from .graph import Graph
from .model import CostModel, PlanEstimate


@dataclass
class SearchResult:
    best: Optional[PlanEstimate]
    design_points: int
    valid_points: int
    ranked: List[PlanEstimate] = field(default_factory=list)

    @property
    def plan(self) -> Optional[dict]:
        return self.best.plan if self.best else None


def exhaustive(graph: Graph, model: CostModel, locations: Sequence[str] = ("dense", "df"), keep: int = 5,
               objective: str = "latency") -> SearchResult:
    key = (lambda e: e.total_s) if objective == "latency" else (lambda e: e.energy_j)
    ranked: List[PlanEstimate] = []
    valid = 0
    for plan in graph.enumerate_plans(locations):
        valid += 1
        est = model.evaluate(plan)
        if not est.feasible:
            continue
        ranked.append(est)
        if len(ranked) > 4 * keep:
            ranked.sort(key=lambda e: (key(e), _plan_cost_tiebreak(e)))
            del ranked[keep:]
    ranked.sort(key=lambda e: (key(e), _plan_cost_tiebreak(e)))
    return SearchResult(ranked[0] if ranked else None, graph.design_space_size(locations), valid, ranked[:keep])


def _plan_cost_tiebreak(e: PlanEstimate):
    # Among equal-latency plans prefer fewer transfers, then moves over copies (frees memory).
    return (len(e.transfers), sum(1 for op in e.plan.get("comm", {}).values() if op and op["op"] == "copy"))


def milp(graph: Graph, model: CostModel, locations: Sequence[str] = ("dense", "df")) -> SearchResult:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp as scipy_milp

    if len(locations) != 2:
        raise ValueError("the MILP formulation supports two locations (dense, df)")
    L = list(locations)
    stages = graph.stages
    slots = list(graph.slots)
    placed = graph.placed_slots
    idx = {}

    def var(name):
        if name not in idx:
            idx[name] = len(idx)
        return idx[name]

    for s in stages:
        for d in L:
            var(("x", s, d))
    for v in placed:
        for d in L:
            var(("y", v, d))
    for v in slots:
        for d in L:
            var(("r", v, d))
            var(("t", v, d))
    n = len(idx)
    c = np.zeros(n)
    big = 1e6  # seconds; stands in for "no kernel"
    for s in stages:
        for d in L:
            onchip = model._onchip_slots(_standalone_plan(graph, s, d, L), d) & model._inputs(s)
            lat = model.stage_latency(s, d, onchip).latency_s
            c[var(("x", s, d))] = lat if math.isfinite(lat) else big
    for v in slots:
        nbytes = model.slot_bytes(v)
        for d in L:
            other = L[1 - L.index(d)]
            c[var(("t", v, d))] = model.system.interconnect.time(other, d, nbytes)
    rows, lo, hi = [], [], []

    def add(coefs, l, h):
        row = np.zeros(n)
        for k, a in coefs:
            row[var(k)] += a
        rows.append(row)
        lo.append(l)
        hi.append(h)

    for s in stages:
        add([(("x", s, d), 1) for d in L], 1, 1)
    for v in placed:
        add([(("y", v, d), 1) for d in L], 1, 1)
    for v in slots:
        info = graph.slots[v]
        for d in L:
            src = ("y", v, d) if info.external else ("x", info.producer, d)
            add([(("r", v, d), 1), (src, -1)], 0, np.inf)                      # resident at its source
            add([(("t", v, d), 1), (("r", v, d), -1), (src, 1)], 0, np.inf)    # transfer if resident elsewhere
            for cons in info.consumers:
                add([(("r", v, d), 1), (("x", cons, d), -1)], 0, np.inf)        # resident where consumed
            if info.is_output and not info.external:
                add([(("r", v, d), 1), (("y", v, d), -1)], 0, np.inf)           # delivered to l_o
        add([(("t", v, d), 1) for d in L], 0, 1)                                # at most one comm op per slot
    for d in L:
        dev = model.system.device(d)
        cap = dev.offchip_bytes + (dev.sram_bytes if dev.persistent_onchip else 0.0)
        add([(("r", v, d), model.profile.slot_bytes[v]) for v in slots
             if graph.slots[v].persistent or graph.slots[v].external], 0, cap)
    res = scipy_milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=np.ones(n),
                     bounds=Bounds(0, 1))
    if not res.success:
        return SearchResult(None, graph.design_space_size(L), 0)
    x = res.x
    plan = {"stages": {s: next(d for d in L if x[var(("x", s, d))] > 0.5) for s in stages},
            "data": {v: next(d for d in L if x[var(("y", v, d))] > 0.5) for v in placed}, "comm": {}}
    for v in slots:
        src = graph.source(plan, v)
        dst = [d for d in L if d != src and x[var(("r", v, d))] > 0.5]
        if not dst:
            continue
        info = graph.slots[v]
        keep_src = any(plan["stages"][cn] == src for cn in info.consumers) or \
            (info.is_output and not info.external and plan["data"][v] == src)
        plan["comm"][v] = {"op": "copy" if keep_src else "move", "to": dst[0]}
    est = model.evaluate(plan)
    return SearchResult(est, graph.design_space_size(L), -1, [est])


def _standalone_plan(graph: Graph, stage: str, loc: str, L: Sequence[str]) -> dict:
    """A plan in which every persistent input of `stage` resides on `loc` (for per-stage on-chip costs)."""
    plan = graph.uniform_plan(loc)
    return plan
