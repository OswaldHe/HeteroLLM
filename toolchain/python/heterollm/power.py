"""Board-power telemetry of the installed devices (measured energy, Fig. 9).

A PowerMeter samples each device's board power in a background thread while a
workload runs, giving the average power per location; energy per request is
average power x latency. Sources, by the PCI address the runtime reports:

  AMD GPU (dense)  sysfs hwmon power1_average / power1_input (microwatts), ~10 ms
  NVIDIA GPU       nvidia-smi --query-gpu=power.draw, ~50 ms
  XRT FPGA (df)    xbutil examine -r electrical (board power), ~0.5-1 s

so measurement windows should last several seconds.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from typing import Callable, Dict, Mapping, Optional, Tuple

Source = Callable[[], Optional[float]]


def amd_gpu_source(bdf: str) -> Optional[Source]:
    """Board power of an amdgpu device from sysfs, or None if not exposed."""
    for name in ("power1_average", "power1_input"):
        files = glob.glob(f"/sys/bus/pci/devices/{bdf}/hwmon/hwmon*/{name}")
        if files:
            path = files[0]

            def read(path=path) -> Optional[float]:
                try:
                    with open(path) as f:
                        return int(f.read().strip()) * 1e-6
                except (OSError, ValueError):
                    return None
            return read
    return None


def nvidia_gpu_source(bdf: str) -> Optional[Source]:
    if not shutil.which("nvidia-smi"):
        return None

    def read() -> Optional[float]:
        try:
            out = subprocess.run(["nvidia-smi", "-i", bdf, "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            return float(out.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None
    return read


def _find_number(obj, key: str) -> Optional[float]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
            r = _find_number(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_number(v, key)
            if r is not None:
                return r
    return None


def xrt_fpga_source(bdf: str) -> Optional[Source]:
    """Board power of an XRT device (xbutil's electrical report)."""
    xbutil = shutil.which("xbutil") or "/opt/xilinx/xrt/bin/xbutil"
    if not os.path.exists(xbutil):
        return None
    tmp = os.path.join(tempfile.mkdtemp(prefix="hl_xbutil_"), "electrical.json")

    def read() -> Optional[float]:
        try:
            subprocess.run([xbutil, "examine", "-d", bdf, "-r", "electrical", "--format", "JSON", "-o", tmp, "--force"],
                           capture_output=True, timeout=10)
            with open(tmp) as f:
                return _find_number(json.load(f), "power_consumption_watts")
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    return read


class PowerMeter:
    """Average board power per location while a workload runs."""

    def __init__(self, sources: Mapping[str, Source], period_s: Optional[Mapping[str, float]] = None):
        self.sources = dict(sources)
        self.period_s = {loc: (period_s or {}).get(loc, 0.01) for loc in self.sources}

    @classmethod
    def for_installed_devices(cls, dense_bus_id: str = "", df_bdf: str = "") -> "PowerMeter":
        """Sources for the GPU and FPGA PCI addresses (from heterollm._C hip_pci_bus_id / fpga_pci_bdf)."""
        sources, period = {}, {}
        if dense_bus_id:
            src = amd_gpu_source(dense_bus_id) or nvidia_gpu_source(dense_bus_id)
            if src:
                sources["dense"], period["dense"] = src, 0.01
        if df_bdf:
            src = xrt_fpga_source(df_bdf)
            if src:
                sources["df"], period["df"] = src, 0.0  # xbutil itself takes ~0.5 s
        return cls(sources, period)

    def _sample(self, seconds: float, work: Optional[Callable[[], None]]) -> Tuple[int, float, Dict[str, float]]:
        samples: Dict[str, list] = {loc: [] for loc in self.sources}
        stop = threading.Event()

        def poll(loc: str):
            while not stop.is_set():
                v = self.sources[loc]()
                if v is not None:
                    samples[loc].append(v)
                if self.period_s[loc]:
                    stop.wait(self.period_s[loc])

        threads = [threading.Thread(target=poll, args=(loc,), daemon=True) for loc in self.sources]
        for t in threads:
            t.start()
        n, t0 = 0, time.perf_counter()
        while True:
            if work is not None:
                work()
                n += 1
            elapsed = time.perf_counter() - t0
            if elapsed >= seconds and all(samples[l] for l in self.sources):
                break
            if work is None:
                time.sleep(0.05)
        stop.set()
        for t in threads:
            t.join()
        return n, elapsed, {loc: statistics.fmean(v) for loc, v in samples.items() if v}

    def idle(self, seconds: float = 2.0, windows: int = 3) -> Dict[str, float]:
        """Settled power with nothing running: the lowest average over `windows`
        consecutive windows of `seconds` (a device that just ran a workload keeps
        high clocks and fans for a while, and reads high at first)."""
        best: Dict[str, float] = {}
        for _ in range(max(1, windows)):
            for loc, w in self._sample(seconds, None)[2].items():
                best[loc] = min(w, best.get(loc, w))
        return best

    def measure(self, work: Callable[[], None], seconds: float) -> Tuple[int, float, Dict[str, float]]:
        """Run `work` back to back for at least `seconds`: (calls, elapsed s, average W per location)."""
        return self._sample(seconds, work)
