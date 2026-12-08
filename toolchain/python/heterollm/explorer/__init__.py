"""HeteroLLM explorer: modeling- and profiling-guided design space exploration.

    counts  = CountModel.collect("dsa", ["seq_len"], params)        # code injection + counting
    graph   = Graph(counts.template.graph)
    system  = load_system("mi210_u55c")                               # device + interconnect profiles
    it      = Explorer(graph, system, counts, profiles).step({"seq_len": 65536})
    print(it.report(graph))                                           # mapping + kernel recommendations
    db      = build_database("dsa", "mi210_u55c", oracle, grid, "seq_len")  # dispatch strategy database
"""
from .counts import CountModel, PipelineProfile, StageCounts, run_hl_count, sample_envs
from .graph import Graph, residency_after
from .hardware import Device, Interconnect, Link, System, list_profiles, load_device, load_system
from .model import CostModel, PlanEstimate, StageEstimate, roofline
from .refine import Explorer, FusionSuggestion, Iteration, ProfileDB, Recommendation
from .search import SearchResult, exhaustive, milp
from .strategy import build_database, lookup

__all__ = [
    "CountModel", "PipelineProfile", "StageCounts", "run_hl_count", "sample_envs", "Graph", "residency_after",
    "Device", "Interconnect", "Link", "System", "list_profiles", "load_device", "load_system", "CostModel",
    "PlanEstimate", "StageEstimate", "roofline", "Explorer", "FusionSuggestion", "Iteration", "ProfileDB",
    "Recommendation", "SearchResult", "exhaustive", "milp", "build_database", "lookup",
]
