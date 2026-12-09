"""HeteroLLM: deployment interface for fine-grained disaggregated LLM inference.

    import heterollm as hl
    m = hl.load("dsa")           # load a predefined pipeline instance
    m.read_memory(c_kv)          # load external memory into the pipeline
    out = m.forward((q_index, w_index, q_attn))   # execute the pipeline

`hl.load` attaches the dispatch strategy database produced by the explorer
(``heterollm.explorer``) for the detected system, so every ``read_memory`` /
``forward`` runs with the mapping that is optimal for the current input
environment (sequence length, batch size, ...). The explorer itself is pure
Python and does not need the compiled core.
"""
from __future__ import annotations

import json
import os
import warnings
from typing import Any, Dict, Iterable, Optional, Sequence, Union

__all__ = ["load", "init_devices", "list_pipelines", "system_signature", "Module", "LocationError", "STRATEGY_DIR"]

STRATEGY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strategies")


def _core():
    try:
        from . import _C  # noqa: WPS433 (compiled on demand by `make python`)
    except ImportError as e:  # pragma: no cover - build hint
        raise ImportError("heterollm._C is not built; run `make python` in toolchain/") from e
    return _C


def __getattr__(name):
    if name == "LocationError":
        return _core().LocationError
    raise AttributeError(name)


def list_pipelines():
    """Names, descriptions and input-environment keys of the kernel library's pipelines."""
    return _core().list_pipelines()


def system_signature() -> str:
    """Hardware signature of the unified runtime ("emulated" without device handlers)."""
    return _core().system_signature()


def _strategy_path(name: str, system: str) -> str:
    return os.path.join(STRATEGY_DIR, f"{name}.{system}.json")


def init_devices(dense: str = "auto", df: str = "emulated", bitstream: str = "", gpu: int = 0,
                 df_name: str = "u55c") -> str:
    """Set up the unified runtime's device handlers (process-wide).

    dense: "hip" | "emulated" | "auto" (HIP when built with it and a GPU is visible)
    df:    "tapa" (FPGA kernels through TAPA; empty bitstream = software simulation) | "emulated"
    Returns the resulting system signature, e.g. "mi210+u55c".
    """
    c = _core()
    c.reset_devices()
    _installed.clear()
    if dense == "hip" or (dense == "auto" and c.hip_available()):
        c.install_hip(gpu)
        _installed["gpu"] = gpu
    if df == "tapa":
        c.install_tapa(df_name, bitstream)
        if bitstream.endswith(".xclbin"):
            _installed["xclbin"] = bitstream
    return c.system_signature()


_installed: dict = {}


def power_meter():
    """A heterollm.power.PowerMeter for the devices installed by init_devices (real GPU / FPGA board)."""
    from .power import PowerMeter
    c = _core()
    bus = c.hip_pci_bus_id(_installed["gpu"]) if "gpu" in _installed else ""
    bdf = c.fpga_pci_bdf() if "xclbin" in _installed else ""
    return PowerMeter.for_installed_devices(bus, bdf)


def load(name: str, *, strategy: Union[str, dict, None] = "auto", plan: Optional[dict] = None,
         system: Optional[str] = None, devices: Optional[dict] = None, **params) -> "Module":
    """Initialize a pipeline instance, its devices and communication channels.

    strategy: "auto" (database for the detected / given system, if any), a path,
              a database dict, or None.
    plan:     a fixed deployment plan (disables runtime scheduling).
    system:   override the detected system signature when picking the database
              (e.g. run the "mi210_u55c" strategy on emulated devices).
    devices:  keyword arguments of init_devices (e.g. {"dense": "hip", "df": "tapa",
              "bitstream": "indexer.xclbin"}); None keeps the current handlers.
    params:   pipeline parameters (sizes, top_k, weights as float arrays, ...).
    """
    if devices is not None:
        init_devices(**devices)
    dep = _core().Deployment(name, params)
    mod = Module(name, dep)
    if plan is not None:
        mod.set_plan(plan)
    elif strategy is not None:
        db = None
        if strategy == "auto":
            path = _strategy_path(name, (system or system_signature()).replace("+", "_"))
            if os.path.exists(path):
                with open(path) as f:
                    db = json.load(f)
        elif isinstance(strategy, dict):
            db = strategy
        else:
            with open(strategy) as f:
                db = json.load(f)
        if db is not None:
            mod.set_strategy(db)
    return mod


def _as_list(x) -> list:
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _to_numpy(x):
    if hasattr(x, "detach") and hasattr(x, "cpu"):  # torch.Tensor without importing torch
        x = x.detach().cpu().numpy()
    import numpy as np
    return np.ascontiguousarray(x)


class Module:
    """A deployed memory processing pipeline."""

    def __init__(self, name: str, dep):
        self.name = name
        self._dep = dep
        self._graph = json.loads(dep.describe())
        slots = self._graph["slots"]
        self._memory_slots = [s["name"] for s in slots if s["external"] and s["role"] == "memory"]
        self._query_slots = [s["name"] for s in slots if s["external"] and s["role"] != "memory"]
        self._output_slots = [s["name"] for s in slots if not s["consumers"] and not s["external"]]
        self.last_stats: Dict[str, Any] = {}

    # ---- deployment interface ------------------------------------------------
    def read_memory(self, *memory, **fields):
        """Load external memory (e.g. the KV cache) and build the memory index."""
        self._set(self._memory_slots, memory, fields)
        self.last_stats = json.loads(self._dep.read_memory())
        return self.last_stats

    def forward(self, inputs=None, **fields):
        """Execute the pipeline on `inputs` (array, tuple of arrays or dict of fields)."""
        if inputs is not None or fields:
            self._set(self._query_slots, () if inputs is None else (inputs,), fields)
        self.last_stats = json.loads(self._dep.forward())
        outs = [self._dep.get_slot(s) for s in self._output_slots]
        outs = [o[0] if len(o) == 1 else tuple(o) for o in outs]
        return outs[0] if len(outs) == 1 else tuple(outs)

    # ---- plans and scheduling ----------------------------------------------------
    @property
    def plan(self) -> dict:
        return json.loads(self._dep.plan())

    def set_plan(self, plan: dict):
        self._dep.apply_plan(json.dumps(plan))

    def set_strategy(self, db: dict):
        self._dep.set_strategy(json.dumps(db))

    def violations(self, plan: dict):
        return self._dep.violations(json.dumps(plan))

    def scheduler_stats(self) -> dict:
        return dict(self._dep.scheduler_stats())

    def env(self) -> dict:
        return dict(self._dep.env())

    def describe(self) -> dict:
        return json.loads(self._dep.describe())

    def example_inputs(self, seed: int = 0, **env):
        """Fill memory and query slots with synthetic data for the given environment."""
        self._dep.example_inputs({k: int(v) for k, v in env.items()}, seed)

    def slot(self, name: str):
        return self._dep.get_slot(name)

    # ---- helpers --------------------------------------------------------------------
    def _set(self, slots: Sequence[str], positional, fields: dict):
        if not slots:
            return
        if len(slots) != 1:
            raise TypeError(f"{self.name} has several input slots {slots}; pass a dict per slot")
        slot = slots[0]
        names = [f for f, _ in self._dep.slot_fields(slot)]
        if fields:
            unknown = set(fields) - set(names)
            if unknown:
                raise TypeError(f"{slot} has no fields {sorted(unknown)} (fields: {names})")
            arrays = [fields[n] for n in names if n in fields]
        elif len(positional) == 1 and isinstance(positional[0], dict):
            return self._set(slots, (), positional[0])
        elif len(positional) == 1 and isinstance(positional[0], (tuple, list)):
            arrays = list(positional[0])
        else:
            arrays = list(positional)
        self._dep.set_slot(slot, [_to_numpy(a) for a in arrays])
