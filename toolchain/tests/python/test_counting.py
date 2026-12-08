"""Code injection + performance counting on a real library pipeline, and the count fit."""
import pytest

from heterollm.explorer import CountModel, PipelineProfile, run_hl_count

P = {"d_latent": 32, "d_index": 16, "index_heads": 4, "heads": 2, "top_k": 16}


def test_injected_counts_match_closed_forms(hl_count):
    B, L, Dl, Di, HI, H, K = 2, 600, 32, 16, 4, 2, 16
    st = run_hl_count("dsa", {"seq_len": L, "batch": B}, P, hl_count=hl_count)["stages"]
    assert st["prepare_mem"]["ops"]["f32.mac"] == B * L * Dl * Di          # projection
    assert st["compute_rel"]["ops"]["i16.mac"] == B * L * HI * Di          # int16 indexer
    assert st["apply_mem"]["ops"]["f32.mac"] == B * H * 2 * K * Dl         # logits + weighted sum
    assert st["apply_mem"]["offchip"]["memory"]["read"] == B * K * Dl * 4  # annotated sparse gather
    assert st["retrieval"]["offchip"]["score"]["read"] == B * L * 4        # automatic slot traffic
    assert st["prepare_mem"]["offchip"]["weights"]["read"] == Dl * Di * 4  # annotated weights


def test_count_model_extrapolates_to_unseen_lengths(hl_count):
    profs = [PipelineProfile.from_report(run_hl_count("dsa", {"seq_len": L, "batch": 1}, P, hl_count=hl_count))
             for L in (400, 800, 1200)]
    model = CountModel(profs)
    direct = PipelineProfile.from_report(run_hl_count("dsa", {"seq_len": 3000, "batch": 1}, P, hl_count=hl_count))
    fit = model.at({"seq_len": 3000, "batch": 1})
    for stage in ("prepare_mem", "compute_rel", "apply_mem"):
        for key, v in direct.stages[stage].ops.items():
            if v > 1000:
                assert fit.stages[stage].ops[key] == pytest.approx(v, rel=0.02), (stage, key)
    for slot, b in direct.slot_bytes.items():
        assert fit.slot_bytes[slot] == pytest.approx(b, rel=1e-6, abs=1.0), slot
