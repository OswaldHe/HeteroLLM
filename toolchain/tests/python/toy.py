"""Synthetic four-stage MPP, counts and hardware for explorer tests (no compiled code needed)."""
from heterollm.explorer import CountModel, Device, Interconnect, Link, PipelineProfile, StageCounts, System


def mpp_describe():
    """describe() of PrepareMem -> ComputeRel -> Retrieval -> ApplyMem (DSA-shaped)."""
    def st(name, kind, phase, ins, outs):
        return {"name": name, "kind": kind, "phase": phase, "covers": [kind], "inputs": ins, "outputs": outs,
                "native": [], "cpp_type": "toy::" + name, "input_types": ins, "output_types": outs}

    def sl(name, role, external, persistent, producer, consumers):
        return {"name": name, "role": role, "type": name, "external": external, "persistent": persistent,
                "bytes": 0, "producer": producer, "consumers": consumers}

    return {
        "stages": [st("prepare_mem", "prepare_mem", "memory", ["memory"], ["memory_index"]),
                   st("compute_rel", "compute_rel", "query", ["memory_index", "input_query"], ["score"]),
                   st("retrieval", "retrieval", "query", ["score"], ["ret_index"]),
                   st("apply_mem", "apply_mem", "query", ["memory", "ret_index", "input_query"], ["output"])],
        "slots": [sl("memory", "memory", True, True, None, ["prepare_mem", "apply_mem"]),
                  sl("memory_index", "memory_index", False, True, "prepare_mem", ["compute_rel"]),
                  sl("input_query", "input_query", True, False, None, ["compute_rel", "apply_mem"]),
                  sl("score", "score", False, False, "compute_rel", ["retrieval"]),
                  sl("ret_index", "ret_index", False, False, "retrieval", ["apply_mem"]),
                  sl("output", "output", False, False, "apply_mem", [])],
    }


def make_counts(per_stage, slot_bytes, envs=(1000, 2000)):
    """CountModel from callables L -> StageCounts / bytes evaluated at two seq_len samples."""
    profs = []
    for L in envs:
        stages = {s: f(L) for s, f in per_stage.items()}
        profs.append(PipelineProfile("toy", {"seq_len": L}, mpp_describe(), stages,
                                     {s: float(b(L)) for s, b in slot_bytes.items()}))
    return CountModel(profs)


def sc(ops=None, reads=None, writes=None, dtype="f32", sram=None):
    off = {}
    for slot, b in (reads or {}).items():
        off.setdefault(slot, {"dtype": dtype, "read": 0.0, "write": 0.0})["read"] = float(b)
    for slot, b in (writes or {}).items():
        off.setdefault(slot, {"dtype": dtype, "read": 0.0, "write": 0.0})["write"] = float(b)
    return StageCounts(dict(ops or {}), off, dict(sram or {}))


def device(name, kind, peak, offchip_bw, sram_bw=1e13, sram_bytes=1e7, launch=0.0, persistent=False, **kw):
    return Device(name, kind, 1e9, {"f32": peak, "i16": peak}, offchip_bw, 1e11, sram_bw, sram_bytes,
                  persistent_onchip=persistent, launch_s=launch, **kw)


def system(dense, df, bw=1e10, latency=0.0):
    link = Link.constant(bw, latency)
    return System("toy", {"dense": dense, "df": df}, Interconnect("toy", {("dense", "df"): link}))
