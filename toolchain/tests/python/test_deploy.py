"""Deployment interface: hl.load / read_memory / forward, dynamic checks and the PyTorch wrapper."""
import numpy as np
import pytest

P = dict(d_latent=32, d_index=16, index_heads=4, heads=2, top_k=16)


def _rope_quantized(x, W, scale):
    k = x @ W
    L, Di = k.shape[-2], k.shape[-1]
    j = np.arange(Di // 2)
    theta = np.arange(L, dtype=np.float32)[:, None] * np.power(np.float32(10000.0), -2.0 * j / Di)[None, :]
    a, e = k[..., 0::2], k[..., 1::2]
    out = np.empty_like(k)
    out[..., 0::2] = a * np.cos(theta) - e * np.sin(theta)
    out[..., 1::2] = a * np.sin(theta) + e * np.cos(theta)
    return np.clip(np.round(out * scale), -32768, 32767).astype(np.int64)


def test_dsa_deployment_matches_numpy(core):
    rng = np.random.default_rng(0)
    B, L, Dl, Di, HI, H, K = 2, 500, 32, 16, 4, 2, 16
    W = (rng.standard_normal((Dl, Di)) / np.sqrt(Dl)).astype(np.float32)
    m = core.load("dsa", w_index=W, **P)
    c_kv = rng.standard_normal((B, L, Dl)).astype(np.float32)
    q_index = rng.integers(-64, 64, (B, HI, Di)).astype(np.int16)
    w_index = rng.random((B, HI)).astype(np.float32)
    q_attn = rng.standard_normal((B, H, Dl)).astype(np.float32)

    m.read_memory(c_kv)
    out = m.forward((q_index, w_index, q_attn))
    assert out.shape == (B, H, Dl) and out.dtype == np.float32
    assert m.env() == {"seq_len": L, "batch": B}

    k = m.slot("memory_index")[0].astype(np.int64)  # PrepareMem: int16(RoPE(c_kv W))
    assert np.abs(k - _rope_quantized(c_kv, W, 64.0)).max() <= 1
    score = (np.maximum(np.einsum("bhd,bld->blh", q_index.astype(np.int64), k), 0) * w_index[:, None, :]).sum(-1)
    ids = m.slot("ret_index")[0]
    for b in range(B):
        chosen = np.zeros(L, bool)
        chosen[ids[b]] = True
        assert score[b, chosen].min() >= score[b, ~chosen].max() * (1 - 1e-6)  # top-k
        for h in range(H):
            rows = c_kv[b, ids[b]]
            logits = rows @ q_attn[b, h] / np.sqrt(Dl)
            p = np.exp(logits - logits.max())
            np.testing.assert_allclose(out[b, h], (p / p.sum()) @ rows, rtol=2e-4, atol=1e-5)


def test_dynamic_type_and_location_checks(core):
    m = core.load("dsa", **P)
    with pytest.raises(TypeError, match="expects f32"):
        m.read_memory(np.zeros((1, 8, 32), np.float64))
    with pytest.raises(TypeError, match="no fields"):
        m.forward(q_vector=np.zeros(4, np.int16))
    with pytest.raises(core.LocationError, match="add move/copy"):
        m.set_plan({"stages": {"prepare_mem": "dense", "compute_rel": "df", "retrieval": "df", "apply_mem": "dense"}})
    with pytest.raises(ValueError, match="even"):
        core.load("dsa", d_index=15)
    assert {p["name"] for p in core.list_pipelines()} >= {"dsa", "lserve", "seer_topk", "seer_threshold", "bm25_rag",
                                                          "hmt", "engram"}


def test_torch_wrapper(core):
    torch = pytest.importorskip("torch")
    from heterollm.torch import HLModule

    attn = HLModule("dsa", **P)
    attn.read_memory(torch.randn(1, 64, 32))
    out = attn(torch.randint(-8, 8, (1, 4, 16), dtype=torch.int16), torch.rand(1, 4), torch.randn(1, 2, 32))
    assert isinstance(out, torch.Tensor) and tuple(out.shape) == (1, 2, 32)
