"""Section VI: dispatch strategy database construction and retrieval."""
from heterollm.explorer import lookup
from heterollm.explorer.model import PlanEstimate
from heterollm.explorer.strategy import build_database

A = {"stages": {"s": "dense"}, "data": {}, "comm": {}}
B = {"stages": {"s": "df"}, "data": {}, "comm": {}}


def _oracle(switch):
    calls = []

    def oracle(env):
        calls.append(env)
        p = A if env["seq_len"] < switch(env.get("batch", 1)) else B
        return PlanEstimate(p, 1e-6)
    return oracle, calls


def test_ranges_merge_and_the_switch_point_is_bisected():
    oracle, calls = _oracle(lambda b: 777)
    db = build_database("toy", "sys", oracle, {"seq_len": [256, 512, 1024, 2048, 4096]}, "seq_len")
    assert [e["when"]["seq_len"] for e in db["entries"]] == [[0, 777], [777, None]]
    assert [e["plan"] for e in db["entries"]] == [A, B]
    assert len(calls) < 5 + 12  # grid + log2(512) bisection steps
    assert lookup(db, {"seq_len": 776})["plan"] == A and lookup(db, {"seq_len": 777})["plan"] == B


def test_batch_buckets_get_their_own_boundaries():
    oracle, _ = _oracle(lambda b: 1000 // b)
    db = build_database("toy", "sys", oracle, {"seq_len": [128, 2048], "batch": [1, 4]}, "seq_len")
    assert lookup(db, {"seq_len": 999, "batch": 1})["plan"] == A
    assert lookup(db, {"seq_len": 999, "batch": 8})["plan"] == B   # batch >= 4 bucket switches at 250
    assert lookup(db, {"seq_len": 249, "batch": 4})["plan"] == A


def test_runtime_consumes_explorer_databases(core):
    m = core.load("dsa", strategy=None, d_latent=32, d_index=16, index_heads=4, heads=2, top_k=8)
    from heterollm.explorer import Graph
    g = Graph(m.describe())
    het = g.with_transfers({"stages": {"prepare_mem": "dense", "compute_rel": "df", "retrieval": "df",
                                       "apply_mem": "dense"}, "data": {"memory": "dense", "input_query": "dense"}})
    db = {"pipeline": "dsa", "system": "emulated",
          "entries": [{"when": {"seq_len": [0, 200]}, "plan": g.uniform_plan("dense")},
                      {"when": {"seq_len": [200, None]}, "plan": het}]}
    m.set_strategy(db)
    for L, expect in ((150, g.uniform_plan("dense")), (300, het)):
        m.example_inputs(seq_len=L, batch=1)
        m.read_memory()
        m.forward()
        assert m.plan == expect
    assert m.scheduler_stats()["switches"] == 2
