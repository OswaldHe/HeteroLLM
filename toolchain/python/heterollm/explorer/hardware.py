"""Pre-registered device, interconnect and system profiles (Section V-A/B).

Device profiles give the hardware-dependent parameters of the roofline model
(Eq. 1): peak compute throughput per precision, on-chip / off-chip bandwidth
and capacity, operating frequency, kernel-launch latency and power.
Interconnect profiles give the measured (or assumed) bandwidth as a
piecewise-linear function of the transfer size, f_comm(B) in Eq. 2.

Units in the JSON files: peak_tops in tera-ops/s where one multiply-accumulate
counts as two ops (the usual TFLOPS convention); bandwidth in GB/s (1e9 B/s);
capacities in MB / GB (1e6 / 1e9 B); latencies in microseconds.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

PROFILE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "profiles")

# Precision classes without native support fall back to the next wider type.
PRECISION_FALLBACK = {
    "f8": ["f8", "f16", "bf16", "f32"], "bf16": ["bf16", "f16", "f32"], "f16": ["f16", "bf16", "f32"],
    "f32": ["f32"], "f64": ["f64", "f32"],
    "i8": ["i8", "u8", "i16", "i32", "f32"], "u8": ["u8", "i8", "i16", "i32", "f32"],
    "i16": ["i16", "i32", "f32"], "u16": ["u16", "i16", "i32", "f32"],
    "i32": ["i32", "f32"], "u32": ["u32", "i32", "f32"],
    "i64": ["i64", "i32", "f32"], "u64": ["u64", "i64", "i32", "f32"],
}

DEFAULT_OP_COST = {"add": 1.0, "mul": 1.0, "mac": 1.0, "div": 4.0, "exp": 4.0, "log": 4.0, "sqrt": 4.0,
                   "cmp": 1.0, "other": 1.0}


@dataclass(frozen=True)
class Device:
    name: str
    kind: str                      # "dense" | "df" | "host"
    freq_hz: float
    peak_macs: Dict[str, float]    # precision -> MAC-equivalent ops per second
    offchip_bw: float              # B/s
    offchip_bytes: float
    sram_bw: float                 # B/s
    sram_bytes: float
    op_cost: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_OP_COST))
    persistent_onchip: bool = False  # keeps persistent data (memory, indices) in SRAM when it fits
    launch_s: float = 0.0
    first_launch_s: float = 0.0
    power_active_w: float = 0.0
    power_idle_w: float = 0.0
    count: int = 1
    source: str = ""

    def peak(self, precision: str) -> float:
        for p in PRECISION_FALLBACK.get(precision, [precision, "f32"]):
            if self.peak_macs.get(p):
                return self.peak_macs[p]
        raise KeyError(f"{self.name} has no compute throughput for precision {precision}")

    def cost(self, op: str) -> float:
        return self.op_cost.get(op, DEFAULT_OP_COST.get(op, 1.0))

    # Eq. 1 in the paper's per-cycle form.
    def ops_per_cycle(self, precision: str) -> float:
        return self.peak(precision) / self.freq_hz

    def cluster(self, n: int) -> "Device":
        """Treat n identical devices as one virtual device (Section V-B)."""
        if n == 1:
            return self
        return replace(self, name=f"{self.name}x{n}", peak_macs={k: v * n for k, v in self.peak_macs.items()},
                       offchip_bw=self.offchip_bw * n, offchip_bytes=self.offchip_bytes * n,
                       sram_bw=self.sram_bw * n, sram_bytes=self.sram_bytes * n,
                       power_active_w=self.power_active_w * n, power_idle_w=self.power_idle_w * n, count=self.count * n)

    @classmethod
    def from_json(cls, d: dict) -> "Device":
        return cls(
            name=d["name"], kind=d["kind"], freq_hz=d["freq_mhz"] * 1e6,
            peak_macs={p: t * 1e12 / 2.0 for p, t in d["peak_tops"].items()},
            offchip_bw=d["offchip_gbps"] * 1e9, offchip_bytes=d["offchip_gb"] * 1e9,
            sram_bw=d["sram_gbps"] * 1e9, sram_bytes=d["sram_mb"] * 1e6,
            op_cost={**DEFAULT_OP_COST, **d.get("op_cost", {})},
            persistent_onchip=d.get("persistent_onchip", False),
            launch_s=d.get("launch_us", 0.0) * 1e-6,
            first_launch_s=d.get("first_launch_us", d.get("launch_us", 0.0)) * 1e-6,
            power_active_w=d.get("power_w", {}).get("active", 0.0),
            power_idle_w=d.get("power_w", {}).get("idle", 0.0),
            source=d.get("source", ""),
        )


@dataclass(frozen=True)
class Link:
    """f_comm: bandwidth (B/s) as a piecewise-linear function of the transfer size (bytes).

    segments: (upper_bound_bytes, slope [B/s per byte], intercept [B/s]); the first
    segment whose upper bound is >= the size applies (measured fits may be discontinuous).
    """
    segments: Tuple[Tuple[float, float, float], ...]
    latency_s: float = 0.0

    def bandwidth(self, nbytes: float) -> float:
        for ub, slope, icpt in self.segments:
            if nbytes <= ub:
                return max(slope * nbytes + icpt, 1.0)
        ub, slope, icpt = self.segments[-1]
        return max(slope * ub + icpt, 1.0)

    def time(self, nbytes: float) -> float:
        if nbytes <= 0:
            return 0.0
        return self.latency_s + nbytes / self.bandwidth(nbytes)

    @classmethod
    def constant(cls, bytes_per_s: float, latency_s: float = 0.0) -> "Link":
        return cls(((math.inf, 0.0, bytes_per_s),), latency_s)

    @classmethod
    def from_json(cls, d: dict) -> "Link":
        lat = d.get("latency_us", 0.0) * 1e-6
        if "segments" in d:  # [{"upperbound": <unit> | -1, "slope": GB/s per <unit>, "intercept": GB/s}, ...]
            unit = {"B": 1.0, "KB": 1024.0, "MB": 1024.0 ** 2}[d.get("unit", "KB")]
            segs = tuple((math.inf if g["upperbound"] < 0 else g["upperbound"] * unit, g["slope"] * 1e9 / unit,
                          g["intercept"] * 1e9) for g in d["segments"])
            return cls(segs, lat)
        if "points" in d:  # [[bytes, GB/s], ...] interpolated linearly, constant beyond the ends
            pts = sorted((float(x), y * 1e9) for x, y in d["points"])
            segs = [(pts[0][0], 0.0, pts[0][1])]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                slope = (y1 - y0) / (x1 - x0)
                segs.append((x1, slope, y0 - slope * x0))
            segs.append((math.inf, 0.0, pts[-1][1]))
            return cls(tuple(segs), lat)
        if "gbps" in d:
            return cls.constant(d["gbps"] * 1e9, lat)
        raise ValueError("link needs segments, points or gbps")


@dataclass
class Interconnect:
    name: str
    links: Dict[Tuple[str, str], Link]
    source: str = ""

    def link(self, src: str, dst: str) -> Link:
        if (src, dst) in self.links:
            return self.links[(src, dst)]
        if (dst, src) in self.links:
            return self.links[(dst, src)]
        raise KeyError(f"interconnect {self.name} has no link {src}->{dst}")

    def time(self, src: str, dst: str, nbytes: float) -> float:
        return 0.0 if src == dst else self.link(src, dst).time(nbytes)

    @classmethod
    def from_json(cls, d: dict) -> "Interconnect":
        links = {}
        for k, v in d["links"].items():
            src, dst = k.split("->")
            links[(src, dst)] = Link.from_json(v)
        return cls(d["name"], links, d.get("source", ""))


@dataclass
class System:
    name: str
    devices: Dict[str, Device]   # location ("dense" | "df" | "host") -> device
    interconnect: Interconnect
    description: str = ""

    def device(self, loc: str) -> Device:
        return self.devices[loc]

    @property
    def locations(self) -> List[str]:
        return [l for l in ("dense", "df") if l in self.devices]


def _load(kind: str, name_or_path: str) -> dict:
    path = name_or_path if name_or_path.endswith(".json") else os.path.join(PROFILE_DIR, kind, name_or_path + ".json")
    with open(path) as f:
        return json.load(f)


def load_device(name: str) -> Device:
    return Device.from_json(_load("devices", name))


def load_interconnect(name: str) -> Interconnect:
    return Interconnect.from_json(_load("interconnects", name))


def load_system(name: str) -> System:
    d = _load("systems", name)
    devices = {}
    for loc in ("dense", "df", "host"):
        if loc in d:
            dev = load_device(d[loc]) if isinstance(d[loc], str) else Device.from_json(d[loc])
            devices[loc] = dev.cluster(d.get("count", {}).get(loc, 1))
    return System(d["name"], devices, load_interconnect(d["interconnect"]), d.get("description", ""))


def list_profiles(kind: str) -> List[str]:
    return sorted(f[:-5] for f in os.listdir(os.path.join(PROFILE_DIR, kind)) if f.endswith(".json"))
