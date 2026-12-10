"""Application-dependent parameters of the model: performance counts (Section V-A).

`hl_count` runs a pipeline's functional definition, instrumented by code
injection, and reports per stage the arithmetic operations by precision and the
off-chip / on-chip traffic, plus the size of every data slot. Counting very
long inputs directly is slow, so counts are collected at a few sample
environments and fitted per counter with a polynomial in the environment
variables (1, x_k, x_k * x_l); CountModel.at(env) evaluates the fit.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_SAMPLES = {
    "seq_len": [8192, 16384, 24576],
    "batch": [1, 2],
    "num_docs": [2000, 4000, 6000],
    "num_memories": [256, 512, 768],
    "tokens": [64, 128, 192],
}


@dataclass
class StageCounts:
    ops: Dict[str, float] = field(default_factory=dict)             # "<prec>.<op>" -> count
    offchip: Dict[str, Dict[str, float]] = field(default_factory=dict)  # slot -> {dtype, read, write}
    sram: Dict[str, float] = field(default_factory=dict)            # prec -> bytes

    def combined(self, other: "StageCounts") -> "StageCounts":
        out = StageCounts(dict(self.ops), {k: dict(v) for k, v in self.offchip.items()}, dict(self.sram))
        for k, v in other.ops.items():
            out.ops[k] = out.ops.get(k, 0.0) + v
        for k, v in other.sram.items():
            out.sram[k] = out.sram.get(k, 0.0) + v
        for slot, t in other.offchip.items():
            cur = out.offchip.setdefault(slot, {"dtype": t["dtype"], "read": 0.0, "write": 0.0})
            cur["read"] += t["read"]
            cur["write"] += t["write"]
        return out

    def minus(self, other: "StageCounts") -> "StageCounts":
        """Incremental counts (self - other), clipped at zero."""
        out = StageCounts()
        for k, v in self.ops.items():
            out.ops[k] = max(0.0, v - other.ops.get(k, 0.0))
        for k, v in self.sram.items():
            out.sram[k] = max(0.0, v - other.sram.get(k, 0.0))
        for slot, t in self.offchip.items():
            o = other.offchip.get(slot, {"read": 0.0, "write": 0.0})
            out.offchip[slot] = {"dtype": t["dtype"], "read": max(0.0, t["read"] - o["read"]),
                                 "write": max(0.0, t["write"] - o["write"])}
        return out


@dataclass
class PipelineProfile:
    """Counts of one pipeline at one input environment."""
    pipeline: str
    env: Dict[str, float]
    graph: dict
    stages: Dict[str, StageCounts]
    slot_bytes: Dict[str, float]

    @classmethod
    def from_report(cls, rep: dict) -> "PipelineProfile":
        stages = {name: StageCounts(dict(s["ops"]), {k: dict(v) for k, v in s["offchip"].items()}, dict(s["sram"]))
                  for name, s in rep["stages"].items()}
        slots = {s["name"]: float(s["bytes"]) for s in rep["graph"]["slots"]}
        return cls(rep["pipeline"], dict(rep["env"]), rep["graph"], stages, slots)


# ---------------------------------------------------------------------------
# Running hl_count
# ---------------------------------------------------------------------------

def find_hl_count() -> str:
    env = os.environ.get("HETEROLLM_HL_COUNT")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.normpath(os.path.join(here, "..", "..", "..", "build", "hl_count"))
    if os.path.exists(cand):
        return cand
    found = shutil.which("hl_count")
    if found:
        return found
    raise FileNotFoundError("hl_count not found: run `make count` in toolchain/ or set HETEROLLM_HL_COUNT")


def _kv(d: Mapping) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(d.items()))


def run_hl_count(pipeline: str, env: Mapping[str, int], params: Optional[Mapping] = None, seed: int = 0,
                 hl_count: Optional[str] = None, cache_dir: Optional[str] = None) -> dict:
    params = dict(params or {})
    key = hashlib.sha1(json.dumps([pipeline, sorted(env.items()), sorted(params.items()), seed]).encode()).hexdigest()[:16]
    if cache_dir:
        path = os.path.join(cache_dir, f"{pipeline}-{key}.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    cmd = [hl_count or find_hl_count(), "--pipeline", pipeline, "--seed", str(seed)]
    if env:
        cmd += ["--env", _kv(env)]
    if params:
        cmd += ["--param", _kv(params)]
    rep = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump(rep, f)
    return rep


def sample_envs(keys: Sequence[str], samples: Optional[Mapping[str, Sequence[int]]] = None) -> List[Dict[str, int]]:
    """Cartesian product of per-key sample values."""
    samples = dict(samples or {})
    values = [samples.get(k, DEFAULT_SAMPLES.get(k, [1])) for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


# ---------------------------------------------------------------------------
# Fitting counts across environments
# ---------------------------------------------------------------------------

def _flatten(p: PipelineProfile) -> Dict[tuple, float]:
    out = {}
    for s, c in p.stages.items():
        for k, v in c.ops.items():
            out[("ops", s, k)] = v
        for k, v in c.sram.items():
            out[("sram", s, k)] = v
        for slot, t in c.offchip.items():
            out[("rd", s, slot)] = t["read"]
            out[("wr", s, slot)] = t["write"]
    for slot, b in p.slot_bytes.items():
        out[("slot", slot)] = b
    return out


def _solve(a: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-300:
            raise ValueError("singular fit; add more distinct sample points")
        m[c], m[piv] = m[piv], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


class CountModel:
    """Counts as a function of the input environment, fitted from samples."""

    def __init__(self, profiles: Sequence[PipelineProfile]):
        if not profiles:
            raise ValueError("CountModel needs at least one sample")
        self.samples = list(profiles)
        self.template = profiles[0]
        keys = sorted(profiles[0].env)
        self.keys = [k for k in keys if len({p.env[k] for p in profiles}) > 1]
        self.basis = [()] + [(k,) for k in self.keys] + list(itertools.combinations(self.keys, 2))
        while len(self.basis) > len(profiles):
            self.basis.pop()
        self.scale = {k: max(p.env[k] for p in profiles) for k in self.keys}
        rows = [self._features(p.env) for p in profiles]
        ata = [[sum(r[i] * r[j] for r in rows) for j in range(len(self.basis))] for i in range(len(self.basis))]
        flats = [_flatten(p) for p in profiles]
        self.coef: Dict[tuple, List[float]] = {}
        self.max_rel_residual = 0.0
        for key in set().union(*flats):
            y = [f.get(key, 0.0) for f in flats]
            atb = [sum(r[i] * y[j] for j, r in enumerate(rows)) for i in range(len(self.basis))]
            c = _solve(ata, atb)
            self.coef[key] = c
            for r, yy in zip(rows, y):
                fit = sum(ci * ri for ci, ri in zip(c, r))
                if abs(yy) > 1e3:
                    self.max_rel_residual = max(self.max_rel_residual, abs(fit - yy) / abs(yy))

    def _features(self, env: Mapping[str, float]) -> List[float]:
        out = []
        for term in self.basis:
            v = 1.0
            for k in term:
                v *= env[k] / self.scale[k]
            out.append(v)
        return out

    def at(self, env: Mapping[str, float]) -> PipelineProfile:
        env = {**self.template.env, **env}
        f = self._features(env)
        val = {k: max(0.0, sum(ci * fi for ci, fi in zip(c, f))) for k, c in self.coef.items()}
        stages = {}
        for name, tmpl in self.template.stages.items():
            sc = StageCounts()
            for k in tmpl.ops:
                sc.ops[k] = val.get(("ops", name, k), 0.0)
            for k in tmpl.sram:
                sc.sram[k] = val.get(("sram", name, k), 0.0)
            for slot, t in tmpl.offchip.items():
                sc.offchip[slot] = {"dtype": t["dtype"], "read": val.get(("rd", name, slot), 0.0),
                                    "write": val.get(("wr", name, slot), 0.0)}
            stages[name] = sc
        slots = {s: val.get(("slot", s), 0.0) for s in self.template.slot_bytes}
        return PipelineProfile(self.template.pipeline, dict(env), self.template.graph, stages, slots)

    @classmethod
    def collect(cls, pipeline: str, keys: Sequence[str], params: Optional[Mapping] = None,
                samples: Optional[Mapping[str, Sequence[int]]] = None, cache_dir: Optional[str] = None,
                hl_count: Optional[str] = None) -> "CountModel":
        profiles = [PipelineProfile.from_report(run_hl_count(pipeline, env, params, hl_count=hl_count,
                                                             cache_dir=cache_dir))
                    for env in sample_envs(keys, samples)]
        return cls(profiles)
