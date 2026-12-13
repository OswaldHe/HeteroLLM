"""Eq. 1 / Eq. 2: roofline per stage, f_comm, launch + transfer accounting, on-chip residency."""
import pytest

from toy import device, make_counts, sc, system
from heterollm.explorer import CostModel, Link, roofline
from heterollm.explorer.hardware import load_interconnect, load_system


def test_roofline_eq1():
    d = device("d", "dense", peak=1e12, offchip_bw=1e11, sram_bw=1e12, sram_bytes=1e6)
    # Compute-bound: 1e9 MACs + 1e8 exps (4 MAC-equivalents each) vs 1e7 off-chip bytes.
    lat, comp, mem = roofline(sc({"f32.mac": 1e9, "f32.exp": 1e8}, reads={"a": 1e7}), d)
    assert comp == pytest.approx(1.4e-3) and mem == pytest.approx(1e-4) and lat == pytest.approx(1.4e-3)
    # Per-cycle form of Eq. 1: max(F / Pi, B / beta) / F_clk.
    assert lat == pytest.approx(max(1.4e9 / d.ops_per_cycle("f32"), 1e7 / (d.offchip_bw / d.freq_hz)) / d.freq_hz)
    # Precision classes are bounded separately and summed.
    lat2, _, _ = roofline(sc({"f32.mac": 1e9, "i16.mac": 1e9}), d)
    assert lat2 == pytest.approx(2e-3)
    # On-chip intermediates beyond the SRAM capacity spill to off-chip memory.
    _, _, mem3 = roofline(sc(sram={"f32": 2e6}), d)
    assert mem3 == pytest.approx(1e6 / 1e12 + 1e6 / 1e11)


def test_piecewise_linear_fcomm_from_measured_segments():
    link = load_interconnect("pcie4_p2p_mi210_u55c").link("df", "dense")
    for kb in (8, 64, 1024, 32768):
        seg = (0.04026108541 * kb + 0.2636861476) if kb <= 128 else (0.00003572910652 * kb + 4.135097206)
        assert link.bandwidth(kb * 1024) == pytest.approx(seg * 1e9, rel=1e-6)
    assert link.bandwidth(1 << 30) == pytest.approx(6.09e9)
    assert link.time(8192) == pytest.approx(8192 / (0.04026108541 * 8 + 0.2636861476) / 1e9)
    assert Link.constant(1e9, 5e-6).time(1000) == pytest.approx(5e-6 + 1e-6)


def _counts():
    return make_counts(
        {"prepare_mem": lambda L: sc({"f32.mac": 100.0 * L}, reads={"memory": 8 * L}, writes={"memory_index": 4 * L}),
         "compute_rel": lambda L: sc({"f32.mac": 10.0 * L}, reads={"memory_index": 4 * L, "input_query": 64},
                                     writes={"score": 4 * L}),
         "retrieval": lambda L: sc({"f32.cmp": 2.0 * L}, reads={"score": 4 * L}, writes={"ret_index": 64}),
         "apply_mem": lambda L: sc({"f32.mac": 1e4}, reads={"memory": 8 * 16, "ret_index": 64, "input_query": 64},
                                   writes={"output": 64})},
        {"memory": lambda L: 8 * L, "memory_index": lambda L: 4 * L, "input_query": lambda L: 64,
         "score": lambda L: 4 * L, "ret_index": lambda L: 64, "output": lambda L: 64})


def test_eq2_sums_stages_launches_and_transfers(graph):
    dense = device("g", "dense", 1e12, 1e11, launch=5e-6)
    df = device("f", "df", 1e11, 1e10, launch=10e-6)
    m = CostModel(graph, system(dense, df, bw=1e9, latency=2e-6), _counts(), {"seq_len": 4000})
    plan = graph.with_transfers({"stages": {"prepare_mem": "dense", "compute_rel": "df", "retrieval": "df",
                                            "apply_mem": "dense"}})
    est = m.evaluate(plan)
    stages = sum(roofline(m.profile.stages[s], dense if plan["stages"][s] == "dense" else df)[0] for s in graph.stages)
    launches = 2 * 5e-6 + 2 * 10e-6
    xfer = (2e-6 + 16000 / 1e9) + (2e-6 + 64 / 1e9) + (2e-6 + 64 / 1e9)  # memory_index, input_query, ret_index
    assert {t[0] for t in est.transfers} == {"memory_index", "input_query", "ret_index"}
    assert est.total_s == pytest.approx(stages + launches + xfer)


def test_persistent_index_stays_on_chip_until_it_overflows(graph):
    df = device("lpu", "df", 1e14, 1e10, sram_bw=1e14, sram_bytes=10_000, persistent=True)
    sysm = system(device("g", "dense", 1e14, 1e12), df)
    plan = graph.with_transfers({"stages": {"prepare_mem": "dense", "compute_rel": "df", "retrieval": "df",
                                            "apply_mem": "dense"}})
    small = CostModel(graph, sysm, _counts(), {"seq_len": 2000}).evaluate(plan)    # 8 KB index fits
    large = CostModel(graph, sysm, _counts(), {"seq_len": 3000}).evaluate(plan)    # 12 KB index spills
    assert small.stages["compute_rel"].latency_s == pytest.approx((8000 + 64 + 8000) / 1e10 - 8000 / 1e10 + 8000 / 1e14)
    assert large.stages["compute_rel"].latency_s == pytest.approx((12000 + 64 + 12000) / 1e10)


def test_decode_scope_charges_only_the_appended_entry(graph):
    m = CostModel(graph, system(device("g", "dense", 1e12, 1e11), device("f", "df", 1e11, 1e10)), _counts(),
                  {"seq_len": 4000}, scope="decode")
    assert m.stage_counts("prepare_mem").ops["f32.mac"] == pytest.approx(100.0)
    assert m.stage_counts("compute_rel").ops["f32.mac"] == pytest.approx(40000.0)
    assert m.slot_bytes("memory_index") == pytest.approx(4.0)


def test_registered_systems_load():
    for name in ("mi210_u55c", "g6e_f2", "trn2_core", "rubin_groq3x8", "trn2x16_wse3"):
        s = load_system(name)
        assert set(s.locations) == {"dense", "df"}
        assert s.interconnect.time("dense", "df", 4096) > 0
    assert load_system("rubin_groq3x8").device("df").sram_bytes == pytest.approx(8 * 500e6)
