"""Section V-C / Fig. 6: modeling + profiling iterations, cautious recommendations and fusion."""
import pytest

from toy import device, make_counts, sc, system
from heterollm.explorer import Explorer, ProfileDB

ENV = {"seq_len": 65536}


def _setup(graph):
    # The model favours the GPU everywhere: higher bandwidth and throughput.
    counts = make_counts({
        "prepare_mem": lambda L: sc({"f32.mac": 500.0 * L}, reads={"memory": 1024 * L}, writes={"memory_index": 256 * L}),
        "compute_rel": lambda L: sc({"i16.mac": 2048.0 * L}, reads={"memory_index": 256 * L}, writes={"score": 4 * L}),
        "retrieval": lambda L: sc({"f32.cmp": 2.0 * L}, reads={"score": 4 * L}, writes={"ret_index": 8192}),
        "apply_mem": lambda L: sc({"f32.mac": 2e7}, reads={"memory": 2048 * 1024, "ret_index": 8192}, writes={"output": 2e5}),
    }, {"memory": lambda L: 1024 * L, "memory_index": lambda L: 256 * L, "input_query": lambda L: 4096.0,
        "score": lambda L: 4 * L, "ret_index": lambda L: 8192.0, "output": lambda L: 2e5})
    gpu = device("gpu", "dense", 2e13, 1.6e12, launch=2e-6)
    fpga = device("fpga", "df", 3e12, 4.6e11, launch=5e-6)
    # Decode scope: PrepareMem and key-index transfers only cover the appended token (Table III).
    return Explorer(graph, system(gpu, fpga, bw=2e10, latency=1e-6), counts, ProfileDB(), scope="decode")


def test_iterations_follow_fig6(graph):
    ex = _setup(graph)
    # Iteration 1: models only -> GPU-only mapping, implement all four GPU kernels.
    it1 = ex.step(ENV)
    assert it1.status == "implement"
    assert set(it1.best.plan["stages"].values()) == {"dense"}
    assert [(r.stage, r.location) for r in it1.recommendations] == [(s, "dense") for s in graph.stages]
    assert "run_dense_kernel" in it1.recommendations[0].template

    # Iteration 2: the GPU kernels miss their model for scoring and top-k (irregular access).
    model = ex.cost_model(ENV)
    for s, factor in {"prepare_mem": 1.2, "compute_rel": 8.0, "retrieval": 60.0, "apply_mem": 1.3}.items():
        ex.profiles.add(s, "dense", ENV, factor * model.modeled_latency(s, "dense"))
    it2 = ex.step(ENV)
    assert it2.status == "implement"
    assert [(r.stage, r.location) for r in it2.recommendations] == [("compute_rel", "df"), ("retrieval", "df")]

    # Iteration 3: the two FPGA kernels confirm the mapping -> converged, explore fusion.
    for s in ("compute_rel", "retrieval"):
        ex.profiles.add(s, "df", ENV, 1.4 * model.modeled_latency(s, "df"))
    it3 = ex.step(ENV)
    assert it3.status == "converged"
    assert it3.best.plan["stages"] == {"prepare_mem": "dense", "compute_rel": "df", "retrieval": "df", "apply_mem": "dense"}
    assert it3.calibration["df"] == pytest.approx(1.4)
    [fusion] = it3.fusions
    assert fusion.stages == ["compute_rel", "retrieval"] and fusion.location == "df" and fusion.gain_us > 0
    assert "heterollm::Fused<toy::compute_rel, toy::retrieval>" in fusion.template
    assert "compute_rel" in it3.report(graph)


def test_cautious_decision_keeps_implemented_mapping_when_accelerator_kernels_underdeliver(graph):
    ex = _setup(graph)
    model = ex.cost_model(ENV)
    for s, factor in {"prepare_mem": 1.2, "compute_rel": 8.0, "retrieval": 60.0, "apply_mem": 1.3}.items():
        ex.profiles.add(s, "dense", ENV, factor * model.modeled_latency(s, "dense"))
    # The first FPGA kernel is far slower than modeled: calibrating the other
    # (unimplemented) FPGA stages by the same factor removes the expected gain.
    ex.profiles.add("compute_rel", "df", ENV, 40.0 * model.modeled_latency("compute_rel", "df"))
    it = ex.step(ENV)
    assert it.status == "converged" and not it.recommendations
    assert set(it.best.plan["stages"].values()) == {"dense"}
