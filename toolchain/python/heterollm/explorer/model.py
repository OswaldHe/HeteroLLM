"""Heterogeneity-aware latency estimation (Section V-A/B, Eq. 1 and Eq. 2).

Eq. 1, per stage s on device d and precision class o_i:
    T_o^d = max( F_i / Pi_d(p_i),  B_i^sram / beta_sram + B_i^off / beta_off ) / F
F_i is the MAC-equivalent operation count (each counted op rescaled by the
device's cost relative to a multiply-add), B^off the off-chip traffic (inputs
and outputs are assumed off-chip) and B^sram the on-chip traffic
(intermediates, plus persistent data that a dataflow device keeps in SRAM when
it fits: B^sram must stay below the on-chip capacity, otherwise it spills).

Eq. 2: T = sum_s sum_d (t_s^d + sum_o T_o^d) delta_s^d + sum_c B_c / f_comm(B_c).

Measured (profiled) stage latencies replace the model where available
(Section V-C). `scope="decode"` models one decoding step: stages of the
memory phase (PrepareMem) and transfers of persistent data only process the
newly appended entry (counts(L) - counts(L-1)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

from .counts import CountModel, PipelineProfile, StageCounts
from .graph import Graph
from .hardware import Device, System

INF = float("inf")


@dataclass
class StageEstimate:
    stage: str
    location: str
    latency_s: float
    compute_s: float = 0.0
    memory_s: float = 0.0
    launch_s: float = 0.0
    source: str = "modeled"   # "modeled" | "profiled" | "calibrated"

    @property
    def bottleneck(self) -> str:
        return "compute" if self.compute_s >= self.memory_s else "memory"


@dataclass
class PlanEstimate:
    plan: dict
    total_s: float
    stages: Dict[str, StageEstimate] = field(default_factory=dict)
    transfers: List[Tuple[str, str, str, float, float]] = field(default_factory=list)  # slot, src, dst, bytes, s
    energy_j: float = 0.0
    feasible: bool = True
    reason: str = ""

    @property
    def transfer_s(self) -> float:
        return sum(t[4] for t in self.transfers)


def roofline(counts: StageCounts, dev: Device, onchip_slots: frozenset = frozenset()) -> Tuple[float, float, float]:
    """Eq. 1 summed over precision classes -> (latency_s, compute_s, memory_s), launch excluded."""
    flops: Dict[str, float] = {}
    for key, n in counts.ops.items():
        prec, op = key.split(".")
        flops[prec] = flops.get(prec, 0.0) + n * dev.cost(op)
    off: Dict[str, float] = {}
    sram: Dict[str, float] = dict(counts.sram)
    for slot, t in counts.offchip.items():
        b = t["read"] + t["write"]
        target = sram if slot in onchip_slots else off
        target[t["dtype"]] = target.get(t["dtype"], 0.0) + b
    # Intermediates beyond the on-chip capacity spill to off-chip memory.
    total_sram = sum(counts.sram.values())
    if total_sram > dev.sram_bytes > 0:
        spill = (total_sram - dev.sram_bytes) / total_sram
        for p in counts.sram:
            off[p] = off.get(p, 0.0) + counts.sram[p] * spill
            sram[p] -= counts.sram[p] * spill
    latency = compute = memory = 0.0
    for p in set(flops) | set(off) | set(sram):
        c = flops.get(p, 0.0) / dev.peak(p) if flops.get(p) else 0.0
        m = sram.get(p, 0.0) / dev.sram_bw + off.get(p, 0.0) / dev.offchip_bw
        latency += max(c, m)
        compute += c
        memory += m
    return latency, compute, memory


class CostModel:
    """Evaluates Eq. 2 for any plan of a pipeline on a system at one environment."""

    def __init__(self, graph: Graph, system: System, counts: CountModel, env: Mapping[str, float],
                 scope: str = "all", incremental_key: Optional[str] = None,
                 measured: Optional[Mapping[Tuple[str, str], float]] = None,
                 calibration: Optional[Mapping[str, float]] = None):
        self.graph, self.system, self.scope = graph, system, scope
        self.env = dict(env)
        self.profile: PipelineProfile = counts.at(env)
        self.measured = dict(measured or {})        # (stage, location) -> seconds
        self.calibration = dict(calibration or {})  # location -> factor applied to modeled latencies
        self.step: Optional[PipelineProfile] = None
        if scope == "decode":
            key = incremental_key or next(iter(counts.keys), None)
            if key is None:
                raise ValueError("decode scope needs an environment key that grows (e.g. seq_len)")
            prev = counts.at({**self.env, key: self.env[key] - 1})
            self.step = self._delta(self.profile, prev)
        self._stage_cache: Dict[Tuple[str, str, frozenset], StageEstimate] = {}

    @staticmethod
    def _delta(cur: PipelineProfile, prev: PipelineProfile) -> PipelineProfile:
        stages = {n: c.minus(prev.stages[n]) for n, c in cur.stages.items()}
        slots = {n: max(0.0, b - prev.slot_bytes.get(n, 0.0)) for n, b in cur.slot_bytes.items()}
        return PipelineProfile(cur.pipeline, cur.env, cur.graph, stages, slots)

    # ---- per stage / per transfer --------------------------------------------------
    def stage_counts(self, stage: str) -> StageCounts:
        if self.step is not None and self.graph.phase(stage) == "memory":
            return self.step.stages[stage]
        return self.profile.stages[stage]

    def slot_bytes(self, slot: str) -> float:
        if self.step is not None and self.graph.slots[slot].persistent:
            return self.step.slot_bytes[slot]
        return self.profile.slot_bytes[slot]

    def stage_latency(self, stage: str, loc: str, onchip: frozenset = frozenset()) -> StageEstimate:
        key = (stage, loc, onchip)
        if key in self._stage_cache:
            return self._stage_cache[key]
        dev = self.system.device(loc)
        if (stage, loc) in self.measured:
            m = self.measured[(stage, loc)]
            if self.step is not None and self.graph.phase(stage) == "memory" and math.isfinite(m):
                # Decode scope charges the memory phase per appended entry: scale the
                # stage's own full-length measurement by incremental/full modeled work.
                full = roofline(self.profile.stages[stage], dev, onchip)[0]
                inc = roofline(self.stage_counts(stage), dev, onchip)[0]
                m = dev.launch_s + max(0.0, m - dev.launch_s) * (inc / full if full > 0 else 0.0)
            est = StageEstimate(stage, loc, m, source="profiled")
        else:
            lat, comp, mem = roofline(self.stage_counts(stage), dev, onchip)
            f = self.calibration.get(loc, 1.0)
            est = StageEstimate(stage, loc, f * (lat + dev.launch_s), f * comp, f * mem, dev.launch_s,
                                source="calibrated" if f != 1.0 else "modeled")
        self._stage_cache[key] = est
        return est

    def modeled_latency(self, stage: str, loc: str) -> float:
        dev = self.system.device(loc)
        return roofline(self.stage_counts(stage), dev)[0] + dev.launch_s

    # ---- persistent data placement ------------------------------------------------------
    def _onchip_slots(self, plan: dict, loc: str) -> frozenset:
        """Persistent slots a SRAM-centric device keeps on chip (greedy by bytes read)."""
        dev = self.system.device(loc)
        if not dev.persistent_onchip:
            return frozenset()
        resident = [s for s, info in self.graph.slots.items()
                    if info.persistent and loc in self.graph.residency(plan, s)]
        reads = {s: sum(self.profile.stages[c].offchip.get(s, {}).get("read", 0.0)
                        for c in self.graph.slots[s].consumers) for s in resident}
        chosen, used = [], 0.0
        for s in sorted(resident, key=lambda x: -reads[x]):
            b = self.profile.slot_bytes[s]
            if used + b <= dev.sram_bytes:
                chosen.append(s)
                used += b
        return frozenset(chosen)

    def _capacity_ok(self, plan: dict) -> Tuple[bool, str]:
        for loc in set(plan["stages"].values()) | set(plan["data"].values()):
            dev = self.system.device(loc)
            need = sum(self.profile.slot_bytes[s] for s, info in self.graph.slots.items()
                       if (info.persistent or info.external) and loc in self.graph.residency(plan, s))
            cap = dev.offchip_bytes + (dev.sram_bytes if dev.persistent_onchip else 0.0)
            if need > cap:
                return False, f"{loc} ({dev.name}) needs {need / 1e9:.2f} GB of resident data > {cap / 1e9:.2f} GB"
        return True, ""

    # ---- Eq. 2 --------------------------------------------------------------------------------
    def evaluate(self, plan: dict) -> PlanEstimate:
        ok, why = self._capacity_ok(plan)
        if not ok:
            return PlanEstimate(plan, INF, feasible=False, reason=why)
        est = PlanEstimate(plan, 0.0)
        onchip = {loc: self._onchip_slots(plan, loc) for loc in set(plan["stages"].values())}
        busy: Dict[str, float] = {}
        for s in self.graph.stages:
            loc = plan["stages"][s]
            se = self.stage_latency(s, loc, onchip.get(loc, frozenset()) & self._inputs(s))
            est.stages[s] = se
            est.total_s += se.latency_s
            busy[loc] = busy.get(loc, 0.0) + se.latency_s
        for slot, op in plan.get("comm", {}).items():
            if not op or op.get("op", "none") == "none":
                continue
            src = self.graph.source(plan, slot)
            nbytes = self.slot_bytes(slot)
            info = self.graph.slots[slot]
            if op.get("op") == "copy" and info.consumer_fraction:  # only the fields read there move
                there = [info.consumer_fraction.get(c, 1.0) for c in info.consumers
                         if plan["stages"].get(c) == op["to"]]
                if there:
                    nbytes *= min(1.0, max(there))
            t = self.system.interconnect.time(src, op["to"], nbytes)
            est.transfers.append((slot, src, op["to"], nbytes, t))
            est.total_s += t
        if math.isinf(est.total_s):
            est.feasible, est.reason = False, "a stage has no kernel on its location"
        for loc, dev in self.system.devices.items():
            if loc == "host":
                continue
            b = busy.get(loc, 0.0)
            est.energy_j += dev.power_active_w * b + dev.power_idle_w * max(0.0, est.total_s - b)
        return est

    def _inputs(self, stage: str) -> frozenset:
        return frozenset(self.graph.stage_info[stage]["inputs"])

    def fused_latency(self, stages: List[str], loc: str) -> float:
        """Modeled latency of fusing adjacent stages: intermediates stay on chip, one launch."""
        dev = self.system.device(loc)
        combined = StageCounts()
        for s in stages:
            combined = combined.combined(self.stage_counts(s))
        produced = {o for s in stages for o in self.graph.stage_info[s]["outputs"]}
        for slot in list(combined.offchip):
            info = self.graph.slots.get(slot)
            if info and slot in produced and info.consumers and all(c in stages for c in info.consumers):
                t = combined.offchip.pop(slot)
                combined.sram[t["dtype"]] = combined.sram.get(t["dtype"], 0.0) + t["read"] + t["write"]
        lat = roofline(combined, dev)[0] + dev.launch_s
        return lat * self.calibration.get(loc, 1.0)
