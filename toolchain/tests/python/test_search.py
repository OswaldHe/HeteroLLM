"""Eq. 3: design space, location constraints (cross-checked with the C++ checker), exhaustive search vs MILP."""
import dataclasses
import itertools
import json
import random

import pytest

from toy import device, make_counts, sc, system
from heterollm.explorer import CostModel, Graph, exhaustive, milp


def _all_plans(g, ops_per_slot):
    for st in itertools.product(("dense", "df"), repeat=len(g.stages)):
        for pl in itertools.product(("dense", "df"), repeat=len(g.placed_slots)):
            for ops in itertools.product(ops_per_slot, repeat=len(g.slots)):
                yield {"stages": dict(zip(g.stages, st)), "data": dict(zip(g.placed_slots, pl)),
                       "comm": {n: op for n, op in zip(g.slots, ops) if op}}


def test_enumeration_is_exactly_the_set_of_valid_plans(graph):
    # Comm options restricted to transfers toward the other device (transfers to self are never valid).
    canon = lambda p: json.dumps(p, sort_keys=True)
    valid = set()
    for p in _all_plans(graph, [None, "move", "copy"]):
        p = {**p, "comm": {n: {"op": op, "to": "df" if graph.source(p, n) == "dense" else "dense"}
                           for n, op in p["comm"].items()}}
        if not graph.violations(p):
            valid.add(canon(p))
    enumerated = {canon(p) for p in graph.enumerate_plans()}
    assert enumerated == valid
    # 2^4 stage placements x 2^3 (l_m, l_i, l_o) x {none, move, copy}^6 slots, pruned by location checking
    assert graph.design_space_size() == 2 ** 4 * 2 ** 3 * 3 ** 6
    assert 0 < len(valid) < graph.design_space_size()


def test_python_and_cpp_location_checks_agree(core):
    m = core.load("dsa", d_latent=32, d_index=16, index_heads=4, heads=2, top_k=8)
    g = Graph(m.describe())
    locs = ("dense", "df")
    opts = [None] + [{"op": o, "to": l} for o in ("move", "copy") for l in locs]
    rng = random.Random(0)
    sample = list(g.enumerate_plans())
    for _ in range(3000):  # random points of the unpruned design space (mostly invalid)
        sample.append({"stages": {s: rng.choice(locs) for s in g.stages},
                       "data": {s: rng.choice(locs) for s in g.placed_slots},
                       "comm": {n: op for n in g.slots if (op := rng.choice(opts))}})
    for p in sample:
        assert len(g.violations(p)) == len(m.violations(p)), p


def _instance(seed, graph):
    r = random.Random(seed)
    per_stage = {s: (lambda a, b: (lambda L: sc({"f32.mac": a * L}, reads={"memory": b * L})))(r.uniform(1, 100), r.uniform(1, 8))
                 for s in graph.stages}
    counts = make_counts(per_stage, {s: (lambda k: (lambda L: k * L))(r.uniform(0.1, 8)) for s in graph.slots})
    sysm = system(device("g", "dense", r.uniform(1e11, 1e13), r.uniform(1e10, 1e12), launch=r.uniform(0, 1e-5)),
                  device("f", "df", r.uniform(1e11, 1e13), r.uniform(1e10, 1e12), launch=r.uniform(0, 1e-5)),
                  bw=r.uniform(1e8, 1e11), latency=r.uniform(0, 1e-5))
    return CostModel(graph, sysm, counts, {"seq_len": r.choice([1000, 50000])})


def test_exhaustive_finds_the_disaggregated_optimum(graph):
    # Scoring and top-k are 50x faster on the dataflow unit, everything else on the dense unit.
    counts = make_counts({"prepare_mem": lambda L: sc({"f32.mac": 1e4 * L}),
                          "compute_rel": lambda L: sc({"i16.mac": 1e3 * L}),
                          "retrieval": lambda L: sc({"i16.mac": 1e3 * L}),
                          "apply_mem": lambda L: sc({"f32.mac": 1e7})},
                         {s: (lambda L: 64.0) for s in graph.slots})
    dense = device("g", "dense", 1e13, 1e12)
    df = dataclasses.replace(device("f", "df", 1e12, 1e11), peak_macs={"f32": 1e11, "i16": 5e14})
    res = exhaustive(graph, CostModel(graph, system(dense, df), counts, {"seq_len": 100000}))
    assert res.plan["stages"] == {"prepare_mem": "dense", "compute_rel": "df", "retrieval": "df", "apply_mem": "dense"}
    assert res.plan["comm"]["memory_index"]["op"] == "move" and res.plan["comm"]["ret_index"]["op"] == "move"
    assert res.plan["comm"]["input_query"]["op"] == "copy"


def test_milp_matches_exhaustive(graph):
    pytest.importorskip("scipy.optimize")
    for seed in range(8):
        model = _instance(seed, graph)
        ex = exhaustive(graph, model).best
        mi = milp(graph, model).best
        assert not graph.violations(mi.plan)
        assert mi.total_s == pytest.approx(ex.total_s, rel=1e-9), seed
