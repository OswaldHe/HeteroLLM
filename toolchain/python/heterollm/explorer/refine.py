"""Combining modeling and profiling (Section V-C, Fig. 6).

Each iteration
  1. builds the per-(stage, device) latency table, using real-system profiles
     where a kernel has been implemented and measured, and the roofline model
     elsewhere; modeled latencies of a device are calibrated by how much its
     measured kernels miss their model (cautious accelerate-or-not decisions);
  2. searches the optimal mapping;
  3. if the mapping needs kernels that do not exist yet, recommends exactly
     those (stage, device) kernels -- only when they are expected to beat the
     best mapping of already implemented kernels by `margin`;
  4. once every stage of the optimal mapping is implemented, the mapping has
     converged and adjacent stages on the same device are explored for fusion
     (combined roofline model with on-chip intermediates), emitting a fused
     stage template for the developer.
"""
from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .counts import CountModel
from .graph import Graph
from .hardware import System
from .model import INF, CostModel, PlanEstimate
from .search import exhaustive


@dataclass
class ProfileDB:
    """Measured stage latencies: (stage, location) -> [(env, seconds)], and power records
    (tools/profile_pipeline.py --energy): per run, the forward latency, the busy time and the
    average board power of each location, and the idle power."""
    data: Dict[Tuple[str, str], List[Tuple[Dict[str, float], float]]] = field(default_factory=dict)
    power: List[dict] = field(default_factory=list)

    @classmethod
    def from_file_data(cls, data) -> "ProfileDB":
        """A profile_pipeline.py output (or a bare measurement list)."""
        if isinstance(data, list):
            return cls.from_json(data)
        db = cls.from_json(data.get("measurements", []))
        db.power = list(data.get("energy", []))
        return db

    def set_idle(self, idle_w: Mapping[str, float]):
        """Settled idle power per location (tools/measure_idle.py), used in place of the
        idle readings taken at the start of each profiling run."""
        self.idle_w = dict(idle_w)

    def measured_power(self) -> Dict[str, Tuple[float, float]]:
        """location -> (active W, idle W). With busy fraction f of a run, average power is
        idle + f (active - idle); runs with f < 5 % say too little about the active power."""
        out = {}
        for loc in sorted({l for r in self.power for l in r.get("power_w", {})}):
            idle = [r["idle_w"][loc] for r in self.power if loc in r.get("idle_w", {})]
            p_idle = statistics.median(idle) if idle else 0.0
            p_idle = getattr(self, "idle_w", {}).get(loc, p_idle)
            act = []
            for r in self.power:
                f = r.get("busy_s", {}).get(loc, 0.0) / r["forward_s"] if r.get("forward_s") else 0.0
                if loc in r.get("power_w", {}) and f >= 0.05:
                    act.append(p_idle + (r["power_w"][loc] - p_idle) / min(f, 1.0))
            if act:
                out[loc] = (statistics.median(act), p_idle)
        return out

    def calibrate_power(self, system: System) -> System:
        """The system with the measured active / idle power of its devices."""
        measured = self.measured_power()
        if not measured:
            return system
        devices = dict(system.devices)
        for loc, (active, idle) in measured.items():
            if loc in devices:
                devices[loc] = replace(devices[loc], power_active_w=active, power_idle_w=idle,
                                       source=devices[loc].source + "; power measured")
        return replace(system, devices=devices)

    def add(self, stage: str, loc: str, env: Mapping[str, float], seconds: float):
        """Record a measurement; a new one replaces the previous one at the same env (re-profiling)."""
        pts = self.data.setdefault((stage, loc), [])
        pts[:] = [(e, v) for e, v in pts if e != dict(env)]
        pts.append((dict(env), seconds))

    def add_run(self, env: Mapping[str, float], plan: dict, stats: dict, native: Optional[Mapping[str, Sequence[str]]] = None):
        """Record a runtime `forward`/`read_memory` statistics dict (stage_us) under its plan."""
        for stage, us in stats.get("stage_us", {}).items():
            loc = plan["stages"][stage]
            if native is None or loc in native.get(stage, ()):
                self.add(stage, loc, env, us * 1e-6)

    def lookup(self, stage: str, loc: str, env: Mapping[str, float], key: Optional[str] = None) -> Optional[float]:
        pts = self.data.get((stage, loc))
        if not pts:
            return None
        for e, v in pts:
            if all(e.get(k) == env.get(k) for k in env):
                return v
        if key is None:
            return None
        # Linear interpolation / extrapolation along `key` among points matching the other keys.
        same = sorted((e[key], v) for e, v in pts if all(e.get(k) == env.get(k) for k in env if k != key))
        if not same:
            return None
        x = env[key]
        if len(same) == 1:
            return same[0][1] * x / same[0][0]
        lo = max([p for p in same if p[0] <= x], default=same[0], key=lambda p: p[0])
        hi = min([p for p in same if p[0] >= x], default=same[-1], key=lambda p: p[0])
        if lo[0] == hi[0]:
            lo, hi = (same[-2], same[-1]) if x > same[-1][0] else (same[0], same[1])
        slope = (hi[1] - lo[1]) / (hi[0] - lo[0])
        if not same[0][0] <= x <= same[-1][0]:
            slope = max(slope, 0.0)  # outside the measured sizes latency does not fall with size
        return max(0.0, lo[1] + slope * (x - lo[0]))

    def to_json(self) -> list:
        return [{"stage": s, "location": l, "env": e, "seconds": v} for (s, l), pts in self.data.items() for e, v in pts]

    @classmethod
    def from_json(cls, items: list) -> "ProfileDB":
        db = cls()
        for it in items:
            db.add(it["stage"], it["location"], it["env"], it["seconds"])
        return db


@dataclass
class Recommendation:
    stage: str
    location: str
    modeled_us: float
    expected_total_us: float
    template: str = ""


@dataclass
class FusionSuggestion:
    stages: List[str]
    location: str
    unfused_us: float
    fused_us: float
    template: str = ""

    @property
    def gain_us(self) -> float:
        return self.unfused_us - self.fused_us


@dataclass
class Iteration:
    status: str                     # "implement" | "converged"
    best: PlanEstimate
    best_implemented: Optional[PlanEstimate]
    table: Dict[Tuple[str, str], Tuple[float, str]]   # (stage, loc) -> (seconds, source)
    recommendations: List[Recommendation] = field(default_factory=list)
    fusions: List[FusionSuggestion] = field(default_factory=list)
    calibration: Dict[str, float] = field(default_factory=dict)

    def report(self, graph: Graph) -> str:
        locs = sorted({l for _, l in self.table})
        lines = ["stage            " + "".join(f"{l:>22}" for l in locs)]
        for s in graph.stages:
            cells = []
            for l in locs:
                v, src = self.table[(s, l)]
                cells.append(f"{'-' if math.isinf(v) else f'{v * 1e6:.1f} us'} ({src[0]})".rjust(22))
            lines.append(f"{s:<17}" + "".join(cells))
        lines.append(f"optimal mapping: {self.best.plan['stages']}  T={self.best.total_s * 1e6:.1f} us")
        if self.best.plan.get("comm"):
            lines.append(f"  communication: {self.best.plan['comm']}")
        if self.status == "implement":
            lines.append("kernel design recommendation:")
            for r in self.recommendations:
                lines.append(f"  implement {r.stage} on {r.location} (modeled {r.modeled_us:.1f} us)")
        else:
            lines.append("converged: every stage of the optimal mapping is implemented")
            for f in self.fusions:
                lines.append(f"  fuse {'+'.join(f.stages)} on {f.location}: {f.unfused_us:.1f} -> "
                             f"{f.fused_us:.1f} us (gain {f.gain_us:.1f} us)")
        return "\n".join(lines)


class Explorer:
    def __init__(self, graph: Graph, system: System, counts: CountModel, profiles: Optional[ProfileDB] = None,
                 scope: str = "all", margin: float = 0.05, locations: Sequence[str] = ("dense", "df"),
                 interp_key: Optional[str] = None):
        self.graph, self.system, self.counts = graph, system, counts
        self.profiles = profiles or ProfileDB()
        self.scope, self.margin, self.locations = scope, margin, tuple(locations)
        self.interp_key = interp_key or (counts.keys[0] if counts.keys else None)

    def _measured(self, env) -> Dict[Tuple[str, str], float]:
        out = {}
        for s in self.graph.stages:
            for l in self.locations:
                v = self.profiles.lookup(s, l, env, self.interp_key)
                if v is None and "+" in s:
                    # A fused stage without its own profile runs its sub-stages back to back
                    # (Fused's default kernel): the sum of their measurements.
                    parts = [self.profiles.lookup(p, l, env, self.interp_key) for p in s.split("+")]
                    v = sum(parts) if all(x is not None for x in parts) else None
                if v is not None:
                    out[(s, l)] = v
        return out

    def calibration(self, env, measured=None) -> Dict[str, float]:
        """Per device: median of measured / modeled over its implemented stages (never below 1)."""
        measured = self._measured(env) if measured is None else measured
        base = CostModel(self.graph, self.system, self.counts, env, self.scope)
        cal = {}
        for l in self.locations:
            ratios = [v / base.modeled_latency(s, l) for (s, ll), v in measured.items()
                      if ll == l and base.modeled_latency(s, l) > 0 and not
                      (self.scope == "decode" and self.graph.phase(s) == "memory")]
            if ratios:
                cal[l] = max(1.0, statistics.median(ratios))
        return cal

    def cost_model(self, env, only_implemented=False) -> CostModel:
        measured = self._measured(env)
        cal = self.calibration(env, measured)
        if only_implemented:
            measured = {**{(s, l): INF for s in self.graph.stages for l in self.locations}, **measured}
        return CostModel(self.graph, self.system, self.counts, env, self.scope, measured=measured, calibration=cal)

    def step(self, env: Mapping[str, float]) -> Iteration:
        model = self.cost_model(env)
        best = exhaustive(self.graph, model, self.locations).best
        impl = exhaustive(self.graph, self.cost_model(env, only_implemented=True), self.locations).best
        table = {}
        for s in self.graph.stages:
            for l in self.locations:
                e = model.stage_latency(s, l)
                table[(s, l)] = (e.latency_s, e.source)
        it = Iteration("converged", best, impl, table, calibration=model.calibration)
        measured = self._measured(env)
        missing = [(s, best.plan["stages"][s]) for s in self.graph.stages
                   if (s, best.plan["stages"][s]) not in measured]  # implemented = profiled
        worth_it = impl is None or best.total_s * (1.0 + self.margin) < impl.total_s
        if missing and worth_it:
            it.status = "implement"
            for s, l in missing:
                it.recommendations.append(Recommendation(s, l, best.stages[s].latency_s * 1e6, best.total_s * 1e6,
                                                         kernel_template(self.graph, s, l)))
            return it
        if missing:  # new kernels would not pay off: deploy the best implemented mapping
            it.best = impl
        it.fusions = self.explore_fusion(model, it.best)
        return it

    def explore_fusion(self, model: CostModel, est: PlanEstimate) -> List[FusionSuggestion]:
        plan, out = est.plan, []
        st = self.graph.stages
        for a, b in zip(st, st[1:]):
            loc = plan["stages"][a]
            if plan["stages"][b] != loc or self.graph.phase(a) != self.graph.phase(b):
                continue
            inter = [o for o in self.graph.stage_info[a]["outputs"] if b in self.graph.slots[o].consumers]
            if not inter or any(c != b for o in inter for c in self.graph.slots[o].consumers):
                continue
            unfused = est.stages[a].latency_s + est.stages[b].latency_s
            fused = model.fused_latency([a, b], loc)
            if fused < unfused:
                out.append(FusionSuggestion([a, b], loc, unfused * 1e6, fused * 1e6,
                                            fused_template(self.graph, a, b, loc)))
        return out


def _cpp_name(t: str) -> str:
    return t.split("::")[-1]


def kernel_template(graph: Graph, stage: str, loc: str) -> str:
    info = graph.stage_info[stage]
    cls = info.get("cpp_type", stage)
    args = [f"const {t}& in{i}" for i, t in enumerate(info.get("input_types", []))]
    args += [f"{t}& out{i}" for i, t in enumerate(info.get("output_types", []))]
    return (f"// Kernel design recommendation: implement '{stage}' on the {loc} unit.\n"
            f"// In the constructor of {cls}: declare_native({{heterollm::Location::{loc.upper()}}});\n"
            f"void {cls}::run_{loc}_kernel({', '.join(args)}) {{\n"
            f"    // data lives on here() == Location::{loc.upper()}; write outputs with out.resize(...)\n"
            f"}}\n")


def fused_template(graph: Graph, a: str, b: str, loc: str) -> str:
    ta, tb = graph.stage_info[a].get("cpp_type", a), graph.stage_info[b].get("cpp_type", b)
    name = f"Fused_{_cpp_name(ta)}_{_cpp_name(tb)}"
    return (f"// Fusion recommendation: {a} + {b} on the {loc} unit (intermediates stay on chip).\n"
            f"class {name} : public heterollm::Fused<{ta}, {tb}> {{\n"
            f"public:\n"
            f"    using heterollm::Fused<{ta}, {tb}>::Fused;\n"
            f"    {name}(std::shared_ptr<{ta}> a, std::shared_ptr<{tb}> b) : Fused(a, b) {{\n"
            f"        declare_native({{heterollm::Location::{loc.upper()}}});\n"
            f"    }}\n"
            f"protected:\n"
            f"    // Override run_{loc}_kernel with the fused kernel; the default runs {a} then {b}.\n"
            f"}};\n"
            f"// compose_pipe(..., heterollm::fuse(<{a} stage>, <{b} stage>), ...)\n")
