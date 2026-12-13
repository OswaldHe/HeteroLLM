"""Deploying DSA with the Pythonic interface and following a strategy database.

    PYTHONPATH=toolchain/python python toolchain/examples/deploy_dsa.py
"""
import numpy as np

import heterollm as hl
from heterollm.explorer import Graph

P = dict(d_latent=64, d_index=32, index_heads=8, heads=4, top_k=64)
m = hl.load("dsa", **P)                       # load a predefined pipeline instance
g = Graph(m.describe())

# A two-entry dispatch strategy database (normally written by `python -m heterollm.explorer strategy`):
# short contexts stay on the dense unit, long ones offload scoring + top-k to the dataflow unit.
offload = g.with_transfers({"stages": {"prepare_mem": "dense", "compute_rel": "df", "retrieval": "df",
                                       "apply_mem": "dense"}, "data": {"memory": "dense", "input_query": "dense"}})
m.set_strategy({"pipeline": "dsa", "system": hl.system_signature(),
                "entries": [{"when": {"seq_len": [0, 4096]}, "plan": g.uniform_plan("dense")},
                            {"when": {"seq_len": [4096, None]}, "plan": offload}]})

rng = np.random.default_rng(0)
for L in (2048, 8192):
    c_kv = rng.standard_normal((1, L, P["d_latent"])).astype(np.float32)
    q_index = rng.integers(-64, 64, (1, P["index_heads"], P["d_index"])).astype(np.int16)
    w_index = rng.random((1, P["index_heads"])).astype(np.float32)
    q_attn = rng.standard_normal((1, P["heads"], P["d_latent"])).astype(np.float32)
    m.read_memory(c_kv)                       # load external memory into the pipeline
    out = m.forward((q_index, w_index, q_attn))  # execute the pipeline
    print(f"L={L}: output {out.shape}, stages on {m.plan['stages']}")
    print("  transfers:", [(t["slot"], t["src"], t["dst"], t["bytes"]) for t in m.last_stats["transfers"]])
print("scheduler:", m.scheduler_stats())
