"""Pipeline graph, location checking and the design space of plans (Eq. 3).

A plan has the same JSON form as the C++ `heterollm::Plan`:

    {"stages": {"prepare_mem": "dense", ...},          # delta_s^d
     "data":   {"memory": "dense", "input_query": "dense", "output": "dense"},  # l_m, l_i, l_o
     "comm":   {"memory_index": {"op": "move", "to": "df"}, ...}}               # C

`Graph.violations` mirrors `heterollm::Pipeline::violations` exactly (a test
cross-checks both over the full design space): any plan that passes location
checking satisfies the location constraints of Eq. 3.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple


def residency_after(src: str, op: Optional[dict]) -> Tuple[str, ...]:
    if not op or op.get("op", "none") == "none":
        return (src,)
    if op["op"] == "move":
        return (op["to"],)
    return (src, op["to"])


@dataclass
class SlotInfo:
    name: str
    role: str
    type: str
    external: bool
    persistent: bool
    producer: Optional[str]
    consumers: List[str]
    # Fraction of the slot's bytes each consumer reads (the runtime moves only those fields).
    consumer_fraction: Dict[str, float] = field(default_factory=dict)

    @property
    def is_output(self) -> bool:
        return not self.consumers


class Graph:
    def __init__(self, describe: dict):
        self.raw = describe
        self.stages: List[str] = [s["name"] for s in describe["stages"]]
        self.stage_info = {s["name"]: s for s in describe["stages"]}
        self.slots: Dict[str, SlotInfo] = {
            s["name"]: SlotInfo(s["name"], s["role"], s["type"], s["external"], s["persistent"], s["producer"],
                                list(s["consumers"]),
                                {c: (b / s["bytes"] if s.get("bytes") else 1.0)
                                 for c, b in s.get("consumer_bytes", {}).items()})
            for s in describe["slots"]}

    def phase(self, stage: str) -> str:
        return self.stage_info[stage]["phase"]

    def native(self, stage: str) -> List[str]:
        return list(self.stage_info[stage].get("native", []))

    @property
    def placed_slots(self) -> List[str]:
        """Slots whose location is a decision variable (external inputs and outputs)."""
        return [n for n, s in self.slots.items() if s.external or s.is_output]

    # ---- location checking ---------------------------------------------------
    def violations(self, plan: dict) -> List[str]:
        v = []
        stages, data, comm = plan.get("stages", {}), plan.get("data", {}), plan.get("comm", {})
        for n in stages:
            if n not in self.stage_info:
                v.append(f"plan names unknown stage '{n}'")
        for n in data:
            if n not in self.slots or not (self.slots[n].external or self.slots[n].is_output):
                v.append(f"plan places '{n}', which is not an external or output slot")
        for n in comm:
            if n not in self.slots:
                v.append(f"plan has comm for unknown slot '{n}'")
        for n in self.stages:
            if n not in stages:
                v.append(f"stage '{n}' has no location")
        if v:
            return v
        for s in self.slots.values():
            if s.external:
                if s.name not in data:
                    v.append(f"external slot '{s.name}' has no location")
                    continue
                src = data[s.name]
            else:
                src = stages[s.producer]
            op = comm.get(s.name)
            if op and op.get("op", "none") != "none" and op["to"] == src:
                v.append(f"{op['op']} of '{s.name}' to {src} where it already resides")
                continue
            res = residency_after(src, op)
            for c in s.consumers:
                if stages[c] not in res:
                    v.append(f"stage '{c}' on {stages[c]} consumes '{s.name}' resident on {{{','.join(res)}}} "
                             f"(add move/copy)")
            if s.is_output and not s.external and s.name in data and data[s.name] not in res:
                v.append(f"output '{s.name}' must end on {data[s.name]} but is on {{{','.join(res)}}}")
        return v

    def residency(self, plan: dict, slot: str) -> Tuple[str, ...]:
        s = self.slots[slot]
        src = plan["data"][slot] if s.external else plan["stages"][s.producer]
        return residency_after(src, plan.get("comm", {}).get(slot))

    def source(self, plan: dict, slot: str) -> str:
        s = self.slots[slot]
        return plan["data"][slot] if s.external else plan["stages"][s.producer]

    # ---- design space ------------------------------------------------------------
    def comm_options(self, locations: Sequence[str]) -> List[Optional[dict]]:
        return [None] + [{"op": op, "to": l} for op in ("move", "copy") for l in locations]

    def design_space_size(self, locations: Sequence[str] = ("dense", "df")) -> int:
        """|placements| x |external/output locations| x |comm options|^|slots| (before pruning)."""
        n = len(locations)
        return n ** len(self.stages) * n ** len(self.placed_slots) * (1 + 2 * (n - 1)) ** len(self.slots)

    def enumerate_plans(self, locations: Sequence[str] = ("dense", "df")) -> Iterator[dict]:
        """All plans that pass location checking (exhaustive, pruned per slot)."""
        names = list(self.slots)
        placed = self.placed_slots
        for st in itertools.product(locations, repeat=len(self.stages)):
            stages = dict(zip(self.stages, st))
            for pl in itertools.product(locations, repeat=len(placed)):
                data = dict(zip(placed, pl))
                per_slot = []
                for n in names:
                    s = self.slots[n]
                    src = data[n] if s.external else stages[s.producer]
                    opts = []
                    for op in self.comm_options(locations):
                        if op and op["to"] == src:
                            continue
                        res = residency_after(src, op)
                        if any(stages[c] not in res for c in s.consumers):
                            continue
                        if s.is_output and not s.external and data[n] not in res:
                            continue
                        opts.append(op)
                    if not opts:
                        break
                    per_slot.append(opts)
                else:
                    for ops in itertools.product(*per_slot):
                        comm = {n: op for n, op in zip(names, ops) if op}
                        yield {"stages": dict(stages), "data": dict(data), "comm": comm}

    def with_transfers(self, plan: dict) -> dict:
        """Mirror of Pipeline::insert_transfers: add the minimal move/copy per slot."""
        plan = {"stages": dict(plan["stages"]), "data": dict(plan.get("data", {})), "comm": dict(plan.get("comm", {}))}
        for n, s in self.slots.items():
            if s.is_output and not s.external:
                plan["data"].setdefault(n, plan["stages"][s.producer])
            if s.external:
                plan["data"].setdefault(n, plan["stages"][s.consumers[0]])
        for n, s in self.slots.items():
            if plan["comm"].get(n):
                continue
            src = self.source(plan, n)
            need = {plan["stages"][c] for c in s.consumers}
            if s.is_output and not s.external:
                need.add(plan["data"][n])
            need.discard(src)
            if not need:
                continue
            keep = any(plan["stages"][c] == src for c in s.consumers)
            plan["comm"][n] = {"op": "copy" if keep else "move", "to": need.pop()}
        return plan

    def uniform_plan(self, loc: str) -> dict:
        return {"stages": {s: loc for s in self.stages}, "data": {s: loc for s in self.placed_slots}, "comm": {}}
