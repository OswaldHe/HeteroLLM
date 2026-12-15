# HeteroLLM toolchain

This directory implements the framework from *HeteroLLM: Efficient Deployment
Framework for Fine-grained Disaggregated LLM Inference* (DAC'27). It has three
parts:

1. **Memory Processing Pipeline (MPP) interface.** A C++ development interface
   with static and dynamic type and location checking, plus a Pythonic
   deployment interface (`hl.load`, `read_memory`, `forward`).
2. **Modeling- and profiling-guided explorer.** Per-stage roofline models,
   real-system profiles and an exhaustive or MILP search over stage and data
   mappings.
3. **Input- and system-aware runtime.** A dispatch strategy database, a
   scheduler that switches mappings as the input changes, and a unified
   runtime with dense, dataflow (DF) and communication handlers.

**Status:** every pipeline runs on an MI210 + U55C node, and every library
stage has a native HIP kernel. The U55C kernels and their bitstreams, and the
performance against GPU-only, are listed in the top-level `README.md`.

```text
toolchain/
├── frontend/include/heterollm/   C++ development interface (header only)
│   ├── data.h        Table II data types, element types, residency, move/copy
│   ├── stage.h       BaseStage, PrepareMem, ComputeRel, Retrieval, ApplyMem, CustomStage
│   ├── fused.h       Fused<S1, S2> (stage fusion with an unfused fallback)
│   ├── pipeline.h    compose_pipe, Plan, location checking, execution, describe()
│   ├── perf.h        Performance Counter API (Session, HL_PERF_* annotations)
│   └── device.h      unified runtime: DeviceHandler (dense/DF), CommHandler
├── runtime/
│   ├── include/heterollm/runtime/strategy.h   dispatch strategy DB + Scheduler
│   ├── include/heterollm/runtime/registry.h   pipeline registry, Deployment
│   └── bindings/_C.cpp                        pybind11 core of `import heterollm`
├── library/          kernel library: dsa, lserve, seer_topk/threshold, bm25_rag, bm25_rerank, hmt, engram, moe
│   ├── hip/          native MI210 kernels (dense handler)
│   └── fpga/         U55C wrappers: TAPA software simulation, RTL co-simulation or XRT (DF handler)
├── python/heterollm/
│   ├── __init__.py   deployment interface: load / read_memory / forward
│   ├── torch.py      HLModule, the PyTorch wrapper for serving frameworks (Fig. 4)
│   ├── explorer/     modeling + profiling guided DSE (pure Python)
│   └── profiles/     device, interconnect and system profiles
├── tools/            counting (inject_counters.py, hl_count.cpp), profiling (profile_pipeline.py,
│                     measure_idle.py, gpu_profile.sh), FPGA flows (fpga_flow, rapidstream_flow,
│                     cosim_profile, csim_test), on-board runs (onboard_profile, board_diag), report.py
├── examples/         custom_mpp.cpp (new MPP in C++), deploy_dsa.py (deployment + strategy)
└── tests/            cpp/ (doctest), python/ (pytest), hw/ (native kernels vs functional definitions)
```

## Build and test

You need a C++17 compiler and GNU make. For the Python side you also need
Python ≥ 3.8 with `numpy`, `pybind11` and `pytest`. `scipy` is optional; the
MILP search uses it. On the VAST cluster, build on a compute node, not on the
head node:

```bash
srun -c8 --mem=16G --pty bash             # add --gpus=mi210:1,u55c:1 for hardware runs
cd toolchain
make PYTHON=$(which python)               # libheterollm.a, python/heterollm/_C*.so, build/hl_count
make test PYTHON=$(which python)          # C++ unit tests + Python tests
make examples && ./build/custom_mpp
PYTHONPATH=python python examples/deploy_dsa.py
```

## 1. Development interface (C++)

The paper's Table II concepts map onto the following code:

| Paper | Code |
| --- | --- |
| `Memory<T>`, `MemoryIndex<T>`, `InputQuery<T>`, `Score<T>`, `RetIndex<int>`, `RetMemory<T>`, `Output<T>` | `data.h`. Each is a distinct C++ type, so `Memory<float>` and `MemoryIndex<float>` cannot be swapped. Derive your own semantic types from them, e.g. `struct FP8Index : MemoryIndex<uint8_t> {}`. Extra tensors are added as fields (`add_typed_field<T>("name")`). |
| `PrepareMem<Memory, MemoryIndex>`, `ComputeRel<MemoryIndex, InputQuery, Score>`, `Retrieval<Score, Memory, RetIndex, RetMemory, mode>`, `ApplyMem<Memory, RetIndex, RetMemory, InputQuery, Output, mode>` | `stage.h`. `mode` is `RetMode::INDEX` or `RetMode::MEMORY`; pass `NoData` for the slot the chosen mode does not use. |
| `BaseStage` and custom stages | `CustomStage<In<...>, Out<...>>` |
| `compose_pipe([Stage1, ...])` | `compose_pipe(std::make_shared<S1>(), ...)` |
| `DT.move(src, dst)`, `DT.copy(src, dst)` | `data.move(src, dst)`, `data.copy(src, dst)`. In a plan they are per-slot comm ops. |
| `enum Location {DF, DENSE}`, `ST.set_device(dev)` | `Location::{HOST, DENSE, DF}`, `stage.set_device(loc)`. `HOST` is where data enters and where the functional definition runs. |
| `execute(*)`, `run_dense_kernel(*)`, `run_df_kernel(*)` | `stage.execute(...)` dispatches on the stage's location. `run_ref_kernel(*)` is the mandatory functional definition. |
| `check_format(*)` | Per data object (`DataBase::check_format`) and per stage (`TypedStage::check_format`). Throws `FormatError`. |

**Type checking.** `compose_pipe` fails to compile when a stage input is not
produced upstream with exactly the same type. Only the bootstrapping roles
`Memory` and `InputQuery` may come from outside the pipeline.
`is_composable_v<S...>` exposes the same check as a trait.

**Location checking.** A plan places every stage, the external data
(`memory`, `input_query`) and the `output`, and attaches at most one `move` or
`copy` to each slot. `Pipeline::violations(plan)` rejects any plan in which a
stage consumes data that is not resident on its location. Outputs inherit the
producer's placement. `insert_transfers(plan)` is an opt-in helper that adds
the minimal move/copy ops; plans are never patched implicitly.
`Stage::execute` also checks residency at run time, which is what raises
`LocationError`.

**Execution.** `read_memory()` runs the memory phase: stages whose inputs are
all persistent, such as PrepareMem. `forward()` runs the rest. Applying a new
plan migrates persistent data (`Memory`, `MemoryIndex`) instead of rebuilding
it. On emulated devices a stage without a native kernel runs its functional
definition on that device's buffers. On a real device it raises
`NotImplementedError`.

**Native kernels.** Override `run_dense_kernel` or `run_df_kernel` and call
`declare_native({Location::DF})` in the constructor. Inside a kernel, access
data with `x.data(here())`. Allocate outputs with `out.resize(shape)`; they are
allocated on the stage's device.

**Fusion.** `fuse(a, b)` builds a `Fused<A, B>` stage. Its inputs are A's
inputs plus B's remaining ones, its outputs are B's outputs, and the
intermediate slot disappears. The default kernels run A then B on one device.
To fuse for real, derive from `Fused`, override the kernel and declare it
native. The explorer emits exactly this template.

See `examples/custom_mpp.cpp` for a complete pipeline.

## 2. Deployment interface (Python)

```python
import heterollm as hl
m = hl.load("dsa", top_k=2048)        # picks python/heterollm/strategies/dsa.<system>.json if present
m.read_memory(c_kv)                    # numpy or torch, dtype-checked against the data types
out = m.forward((q_index, w_index, q_attn))
m.plan, m.last_stats, m.scheduler_stats(), m.env()
```

`hl.load(name, strategy=db | path | "auto" | None, plan=..., system=...,
**params)` supports both runtime scheduling and fixed plans. Wrong element
types raise `TypeError`, format violations raise `ValueError`, and invalid
plans raise `hl.LocationError`. `heterollm.torch.HLModule` wraps a pipeline as
an `nn.Module`; the same wrapper serves every method by changing the pipeline
name.

| Pipeline | Stages (Prepare / Relevancy / Retrieval / Apply) | Env keys |
| --- | --- | --- |
| `dsa` | int16 RoPE key index / lightning indexer / top-k / sparse latent attention | seq_len, batch |
| `dsa`, `precision="int8"` | as `dsa`; the indexer scales q and k per vector by a power of two into int8 and sums the heads exactly in fixed point | seq_len, batch |
| `lserve` | page min-max / max-reduction bound / top-k pages / block-sparse attention | seq_len |
| `lserve`, `precision="int8"` | as `lserve`; query and page min/max scaled by a power of two into int8, exact int8 bound | seq_len |
| `lserve`, `variant="maxdot"` | int16 keys / max over the page of the int16 dot / top-k pages / block-sparse attention | seq_len |
| `seer_topk`, `seer_threshold` | pooled + projected gate keys / gate softmax / top-k or threshold / block-sparse attention | seq_len |
| `seer_*`, `variant="int"` | int16 gate keys / raw int16 dot (no softmax) / top-k or `score > int_threshold` / block-sparse attention | seq_len |
| `bm25_rag` | TF-IDF partial scores / BM25 / top-k docs / prompt building (`variant="manual"`: the manual kernel's term = doc mod 16 semantics) | num_docs |
| `bm25_rerank` | as `bm25_rag` (top-32 candidates) / ApplyMem: cross-encoder reranking (one transformer layer), prompt from the best `rerank_keep` (2-stage RAG) | num_docs |
| `hmt` | key projection / cross-attention / soft recall (memory) / prepend (memory) | num_memories |
| `engram` | table layout / 64-bit n-gram hash / gather (memory) / gated residual (memory) | tokens |
| `engram`, `variant="deepseek"` | int16 table layout / multiplicative-xor 2-3-gram hash / gather + int16 KV projection (memory) / RMSNorm gate + short conv + residual (memory) | tokens |
| `moe` | int16 router table / sigmoid router / grouped top-k experts / int16 expert FFNs of the resident experts | tokens |

The non-default variants reproduce the manual-deployment kernels in `kernels/`
exactly, so a bitstream built for them can be wrapped and checked
bit-for-bit (or to float rounding where the kernel uses `exp`).
`indexer="fused"` fuses ComputeRel+Retrieval; `indexer="fpga"` uses the
U55C kernel of the variant (see Hardware backends). The `moe` defaults are
DeepSeek-V3.2's: 256 resident experts of hidden 7168 and inter 2048, about 22 GB
of int16 weights. For counting and exploration, pass `resident=` (experts held by
the device), or smaller `hidden=`/`inter=`/`experts=`.

## 3. Explorer: modeling and profiling guided DSE

```bash
export PYTHONPATH=python HETEROLLM_HL_COUNT=build/hl_count
python -m heterollm.explorer profiles
python -m heterollm.explorer count    --pipeline dsa --env seq_len=16384,batch=1
python -m heterollm.explorer explore  --pipeline dsa --system mi210_u55c --env seq_len=65536 --scope decode \
                                      [--profiles measured.json]
python -m heterollm.explorer strategy --pipeline dsa --system mi210_u55c --scope decode \
                                      --sweep seq_len=4096:1048576:x2 --grid batch=1,4,32 \
                                      --out python/heterollm/strategies/dsa.mi210_u55c.json
python -m heterollm.explorer project  --pipeline dsa --systems rubin_groq3x8,trn2x16_wse3 \
                                      --sweep seq_len=262144,524288,1048576 --scope decode
```

- **Performance counting.** `tools/inject_counters.py` rewrites every
  `run_ref_kernel` and `ref_*` body so that it counts arithmetic by operation
  and precision. A MAC is counted at its multiplicands' precision; address
  arithmetic inside `[]` is ignored. Each stage execution also records the
  off-chip traffic of its inputs and outputs. Developers refine the counts
  with `HL_PERF_OPS`, `HL_PERF_READ_BYTES` (e.g. sparse gathers),
  `HL_PERF_OFFCHIP_BYTES` (weights) and `HL_PERF_SRAM_BYTES`. `hl_count`
  reports these counts per stage. `CountModel` counts a few sample
  environments and fits every counter, so long contexts never have to be
  counted directly.
- **Model (Eq. 1–2).** Per stage, device and precision class:
  `max(F / Π_d(p), B_sram / β_sram + B_off / β_off)`. Operations are rescaled
  by the device's cost relative to a multiply-add. On devices with
  `persistent_onchip` (LPU, WSE, GPSIMD), persistent data stays in SRAM while
  it fits and spills otherwise. A plan's latency adds launch latencies and
  `B / f_comm(B)` for every transfer, where `f_comm` is the piecewise-linear
  bandwidth from the interconnect profile. `--scope decode` charges
  PrepareMem and persistent-data transfers only for the appended token.
- **Search (Eq. 3).** `Graph.enumerate_plans` covers stage placements, l_m,
  l_i and l_o, and {none, move, copy} for every slot, pruned slot by slot with
  the same rules as the C++ checker; a test cross-checks the two. For the
  four-stage MPP that is 2⁴·2³·3⁶ design points. `search.milp` is the MILP
  formulation for pipelines that grow with custom stages.
- **Iterative refinement (Fig. 6).** `Explorer.step(env)` replaces the model
  with measured stage latencies where kernels exist. It calibrates each
  device's remaining models by how far its measured kernels miss them, then
  either recommends the missing (stage, device) kernels, with a C++ stub, or,
  once converged, explores fusing adjacent stages on one device and emits a
  `Fused<...>` template. A recommendation is made only when it beats the best
  already-implemented mapping by `--margin`. Measurements come from
  `ProfileDB.add_run(env, plan, stats)` with the runtime's `forward()`
  statistics.
- **Strategy database (Sec. VI).** `strategy` sweeps the environment, merges
  equal plans into ranges and bisects the exact switch points. `hl.load`
  picks up the result.

**Profiles.** Profiles live in `python/heterollm/profiles/{devices,interconnects,systems}`.
Units are TFLOPS-style `peak_tops` (one MAC = 2 ops), GB/s, MB/GB and µs. The
MI210↔U55C P2P curve is the measured fit from the old
`backend/modeling/pcie_config`. Values not measured on our systems (Rubin,
Groq 3, WSE-3, Trainium engines, power numbers, ...) say `assumed` in
`source`; replace them before trusting projections.

## 4. Runtime scheduling

`runtime::StrategyDB` maps environment ranges to plans. `runtime::Scheduler`
queries it only when the detected environment (`detect_env`, e.g. seq_len and
batch from the KV cache) leaves the current entry's range. That covers
decoding, where seq_len grows by one per step and the database is touched only
at switch points. On a switch, `Pipeline::apply_plan` updates stage and data
locations and migrates persistent data. Devices are reached only through
`UnifiedRuntime` handlers, so the hardware milestones can install HIP (dense),
XRT (DF) and P2P comm handlers without changing pipelines.

**Token streams** (`runtime/stream.h`). `run_stream(arrivals, policy, ops)`
processes queries that arrive over time (decode tokens of independent requests)
in groups as they come. A pipeline splits into front stages
(ComputeRel+Retrieval, on the DF or dense unit) and a back stage (ApplyMem, on
the dense unit). Three policies:
- `DENSE_ONLY`: continuous batching on the dense unit.
- `STATIC`: per group, the faster front by the latency model, one unit at a time.
- `DYNAMIC`: a DF worker thread runs the front stages of arrived queries while
  a dense worker runs the back stage of groups routed earlier. When the DF unit
  is busy and the model says the dense unit finishes sooner, the dense worker
  routes queries itself.

With `reuse`, the dense worker builds each back group by shared keys
(`StreamOps::keys`, for MoE the resident experts a token selected): first the
oldest routed query and the queries sharing its keys, then the keys most pooled
queries share. A dense worker with nothing routed may also take the whole
arrived backlog while the DF unit is busy. `StreamOps` binds the scheduler to
stages and data. `lib::moe::TokenStream` does this for MoE. Its GPU FFN can be
`ExpertFFN(grouped = true)` (`ffn="grouped"`), which reads each resident
expert's weights once per call for every token that selected it. Its outputs
are bitwise those of the per-pair kernel. `tools/hl_stream.cpp` (`make stream`) calibrates the latency
models on the installed devices, times each policy for burst or Poisson
arrivals, and checks every policy against one full dense batch.

## Hardware backends

```bash
srun --gpus=mi210:1,u55c:1 -c8 --mem=48G --pty bash
make HIP=1 TAPA=1 PYTHON=$(which python)   # objects in build-hip-tapa/; HIP=1 or TAPA=1 alone also work
./build-hip-tapa/heterollm_tests -tc="hw:*"  # native kernels vs functional definitions
```

- **`HIP=1`: Dense Handler.** Data lives in `hipMalloc` buffers
  (`runtime/hip/hip_device.cpp`). Every library stage has a native HIP kernel
  (`library/hip/*.cpp`). Integer and quantization stages avoid FMA
  contraction, so they are bit-identical to the functional definition:
  int16 indices, lightning indexer, page bounds, BM25 index and scores,
  hashes, the Engram projection, the MoE router table and top-k. Stages
  with `exp` or float GEMMs match to float rounding.
  - DSA: rocBLAS key projection, then RoPE and int16; register-blocked int16
    lightning indexer; stable radix-sort top-k, shared by every float
    `TopKRetrieval`; gather, then rocBLAS sparse attention.
  - BM25 index building: segmented radix sort, run-length encoding and
    scans. Only the idf of each distinct term (one `log` per term) is computed
    on the host.
- **`TAPA=1`: DF Handler.** The kernels in `kernels/` are wrapped as fused
  DF stages (`library/fpga/*.cpp`). A wrapper runs TAPA software simulation
  when no bitstream is given and XRT when given an `.xclbin`. The XRT path
  keeps memory-side buffers resident in HBM until their data version changes.

  | Pipeline (`indexer="fpga"`) | Kernel | Fused stages | Design / constraints |
  | --- | --- | --- | --- |
  | `dsa`, `precision="int8"` | `dsa_indexer/dsa8_indexer_top` | ComputeRel+Retrieval | 4 key channels, each 4 groups of 16 heads on 256 DSPs (two heads per DSP); one key per cycle; exact 32-lane radix top-2048 on chip; up to 512K tokens |
  | `dsa` (64 index heads, int16) | `dsa_indexer/dsa_indexer_top` | ComputeRel+Retrieval | 4 key channels × 1024 int16 MACs per cycle; head sum in head order (bit-identical scores); exact radix-select top-2048 on chip; up to 512K tokens |
  | `dsa` (16 index heads) | `dsa_indexer/indexer_top` (manual) | ComputeRel+Retrieval | width 128, top-k 2048, seq_len ≥ 2048 and a multiple of 16 |
  | `bm25_rag`, `bm25_rerank` | `bm25/bm25_pre_top` (precomputed) or `bm25/indexer_top` (manual) | ComputeRel+Retrieval | precomputed: 16 document channels × 16 lanes, documents grouped by length, per-channel sorted top-64 and a final merge |
  | `lserve`, `precision="int8"` | `lserve/lserve_bound8_top` | ComputeRel+Retrieval | int8 page min/max resident on chip across calls (up to 1M tokens); a call reloads only the pages from `reload_from` on; per-channel top-64 through a 16 -> 4 -> 1 merge tree |
  | `lserve` | `lserve/lserve_bound_top` (bound) or `lserve/indexer_lserve_long` (maxdot) | ComputeRel+Retrieval | bound: 16 page channels, per-channel sorted top-64 and a final merge (canonical order) |
  | `seer_*`, `variant="int"` | `seerattention/seer_{topk,threshold}_hl_top` | ComputeRel+Retrieval | gate keys resident over 16 channels (only the query moves per call), exact integer scores; top-k: per-channel sorted top-64 and a merge; threshold: ids in ascending order. d_gate 128, top-k ≤ 64 |
  | `seer_*`, `variant="int"`, `fpga_kernel="manual"` | `seerattention/indexer_seer_{token_budget,threshold}` | ComputeRel+Retrieval | manual-deployment kernels; d_gate 128, top-k ≤ 64 |
  | `hmt` | `hmt/hmt_recall_top` | ComputeRel+Retrieval | keys over 4 channels, scores and two-pass softmax on chip, recall over 16 channels; d_key 128, d_model 4096 |
  | `engram`, `variant="deepseek"` | `deepseek_engram/engram_fpga_top` | ComputeRel+Retrieval | 4 tokens per weight read, weights over 16 ports, heads h and h + 8 share table port h (29 ports; the U55C HBM subsystem takes at most 32), pipelined table gathers; 16 heads × 64, the kernel's hash moduli (`rows_per_head=0`), [5120 × 1024] projection |
  | `moe` | `moe/moe_fpga_top` | ComputeRel+Retrieval+ApplyMem | hidden 7168, inter 2048, 256 experts, top-8 in 2 groups, zero dequant shifts; about 34 resident experts per half on the board |

  The GPU-FPGA plans of the paper run the fused stage on DF and the other
  stages on DENSE. `tools/fpga_flow.sbatch` runs HLS, RTL cosim and the v++
  link without a board; `tools/cosim_profile.sbatch` profiles each wrapper
  against its `.xo`. In RTL co-simulation the stage time is the simulated kernel
  time plus a launch overhead (`HETEROLLM_COSIM_LAUNCH_US`, default 15 us).
  Float operators would simulate as the Floating-Point IP's gate-level
  netlist (DSP48 primitives), which is orders of magnitude slower than the
  rest of the design; `tools/sim_float_models.py` makes a simulation-only
  copy of the .xo in which every float IP instance is a behavioral model with
  the same ports, latency and rounding (cycle counts unchanged), and both
  co-simulation scripts use it (`FLOAT_IP=1` keeps the IP).
  Link configs request 300 MHz; the Vitis shell scales the kernel clock to
  what the implementation closes (`xclbinutil --info` reports it). Kernels
  that a plain v++ link cannot route on the U55C (the placer crowds one SLR)
  go through `tools/rapidstream_flow.sbatch`. It floorplans the TAPA tasks
  over the device's 2 x 3 slots with RapidStream (`kernels/rapidstream/`,
  optional cell assignments in `floorplan_<kernel>.json`; `SOLUTION=<n>`
  implements another of its floorplans) and pipelines the inter-slot streams.
  The flow always applies `tools/rs_fix_global_fsm.py` to the generated .xo:
  RapidStream's global FSM never drives `global_fsm_ap_done`, and without the
  fix every run after the first returns at once. For a plain link,
  `tools/xo_floorplan.py` pipelines the kernel reset per instance, puts relay
  FIFOs (`tools/hl_relay_fifo.v`) on streams that cross SLRs, and writes soft
  pblocks (`fpga_flow.sbatch` with `TIMING=1`). `tools/xilinx_env.sh` selects
  the releases: Vitis HLS 2024.2 through TAPA, Vivado/Vitis 2026.1 for the
  link.
- **GPU↔FPGA P2P.** With a deployment bitstream installed, DF buffers up to
  `HETEROLLM_P2P_MAX_MB` (default 4 MB: queries, ids, outputs) are XRT p2p
  buffers in U55C HBM, mapped for the host and registered with the GPU
  (`hipHostRegister` with IoMemory). GPU↔FPGA transfers are then single DMAs,
  and the DSA and HMT kernels use these buffers in place: their per-call ports
  reach every HBM bank. Larger memory-side data is host-staged and packed once
  per version into resident kernel buffers. P2P buffers are used only when the
  card's sysfs `p2p_enable` is set: with P2P disabled in the shell (a 256 MB BAR
  on the U55C) XRT still maps p2p buffers for the host, but the GPU cannot reach
  them and host access through the BAR is slower than DMA for per-call data
  (256 B: 23 us to write, 31 us to read, against 21 and 16 us by DMA), so data
  then moves by DMA through host memory. `HETEROLLM_P2P=0` disables P2P,
  `=force` skips the check. Host stores through the mapping are fenced and
  read back before a kernel starts or a peer reads.
  `tests/hw/test_p2p_hw.cpp` checks both directions and measures bandwidth.
- **XRT path.** `library/fpga/xrt_kernel.*` programs the device once per
  bitstream. It drives the compute unit through its control registers
  (arguments, `ap_start`, polled `ap_done`), because XRT 2.14's scheduler
  round trip costs ~55 us per call; `HETEROLLM_XRT_DIRECT=0` uses the
  scheduler.
  - **Small transfers.** A per-call transfer (at most 1 MB) costs ~14 us of
    DMA latency regardless of its size, so wrappers move each call's data in as
    few transfers as possible. These transfers sync on a worker thread that
    keeps spinning for 20 ms after its last transfer, because a caller that
    slept through a GPU stage wakes from a deep idle state and each DMA then
    takes ~21-24 us. `HETEROLLM_XRT_DMA_SPIN_MS` sets the spin time, and
    `HETEROLLM_XRT_DMA_THREAD=0` syncs in the caller.
  - **Memory banks.** A buffer that a kernel reads through a port reaching
    every HBM bank is placed with `XrtKernel::buffer_in_bank` in a bank that
    no streaming port uses. XRT's default placement can put it in a key
    reader's bank, where its reads stall behind that reader's traffic.
  - **Poisoning.** Buffers up to 1 MB are poisoned when allocated (every byte
    0xff: ids -1, floats NaN). HBM keeps its contents across runs and
    processes, so a kernel that never writes its output fails its check
    instead of returning an earlier run's results. `HETEROLLM_XRT_POISON=1`
    poisons larger buffers too.
  - **Debugging.** `HETEROLLM_XRT_VERBOSE=1` prints per-call phase times
    (pack, setup, query, run, ids). `HETEROLLM_XRT_DUMP=<dir>` writes the int8
    DSA's inputs and returned ids for replay. `HETEROLLM_XRT_DEVICE` selects
    the device.
- **Per-call data movement.** A stage declares the input fields it reads
  (`declare_input_fields<T>(mask)`); the runtime copies only those fields to
  the stage's device and the explorer charges only their bytes (HMT sends the
  projected query to the FPGA, not the segment's embeddings). Released
  replicas up to 16 MB stay allocated as per-location spares, so data that
  moves between the GPU and the FPGA on every call is not reallocated (on the
  board, an XRT p2p buffer registered with the GPU) each time.
- **Selecting devices from Python:**
  `hl.load("dsa", indexer="fpga", devices={"dense": "hip", "df": "tapa", "bitstream": "indexer.xclbin"})`,
  or `hl.init_devices(...)`. Native kernels only run when their real handler
  is installed; on emulated devices the functional definition runs.
- **Profiling.** `tools/profile_pipeline.py` measures every native kernel
  under fixed plans and writes ProfileDB JSON (e.g.
  `python/heterollm/profiles/measured/dsa.mi210.json`); pass it to the
  explorer with `--profiles`. In decode scope, a memory-phase measurement
  calibrates its own per-token model. `--check` compares every sweep point
  with the functional definitions on the host. A plan with DF stages is also
  compared with the same plan with those stages on the host, on the same
  inputs, and that comparison decides the check. Before the timed runs, every
  plan runs back to back for `--warmup-seconds` (0.25 s), so latencies are
  those of continuous decoding: the host's cores ramp their clocks over tens of
  milliseconds, and until they have, each small host-FPGA DMA takes 25-35 us
  instead of about 14 us.
  `tools/onboard_profile.sbatch` runs the board tests and then the GPU-only
  and GPU-FPGA profiles of every workload on an MI210 + U55C node:
  - `ONLY="dsa_int8 hmt"` profiles only those workloads;
  - `SKIP_TESTS=1` skips the tests;
  - `TESTS="pattern;..."` runs only some test groups;
  - `OUT=<dir>` writes the profiles to another directory (comparisons).

  `tools/board_diag.sh` prints the wrappers' phase times.
- **Measured energy.** `profile_pipeline.py --energy SECONDS` runs each plan
  back to back while `heterollm.power` samples board power:
  - MI210: sysfs hwmon, found through the GPU's PCI address (about 10 ms per sample).
  - U55C: `xbutil` electrical report (about 1 s per sample).

  It records the average power, the busy time per location and the energy per
  call. Given such profiles, the explorer replaces the devices' datasheet
  active/idle power with the measured values. Idle power is a device
  property: `tools/measure_idle.py` measures it once the device has settled
  (the lowest of several windows) and the report uses it for every workload;
  the MI210 idles at about 44 W.
  `tools/gpu_profile.sh` measures the GPU-centric baseline (latency + energy)
  of every workload.
- **Results.** `tools/report.py` runs the explorer on the measured profiles
  of every workload. It prints the deployed mapping, latency, energy, and
  speedup / energy reduction over GPU-only, and over the manual GPU-FPGA
  deployment where its kernels are profiled (`*_manual`, `lserve_maxdot`,
  `bm25_manual`), i.e. the paper's Table III and Figs. 8-9. Rows marked `measured` use only profiled kernels.
  With P2P disabled on the card (`p2p.mi210_u55c.json`: not direct), FPGA stages profiled on the
  board already include their DMA between FPGA HBM and host memory, so the report prices the
  plan's GPU<->FPGA transfers as host copies (25 GB/s plus 5 us each, fitted to the board's
  end-to-end forward times) instead of with the P2P curve.
  `--allow-modeled` adds projected rows for kernels that are not profiled yet;
  their DF latencies stay uncalibrated until FPGA kernels are measured. A fused
  stage without its own profile is costed as the sum of its profiled parts,
  since its default kernel runs them back to back.

**DSA on MI210, measured** (d_latent 512, d_index 128, 64 index heads, 16 heads, top-k 2048, batch 1):

| seq_len | PrepareMem | ComputeRel | Retrieval | ApplyMem |
| --- | --- | --- | --- | --- |
| 8K | 98 µs | 139 µs | 57 µs | 63 µs |
| 32K | 278 µs | 330 µs | 60 µs | 63 µs |
| 128K | 992 µs | 1150 µs | 94 µs | 87 µs |
| 512K | 4244 µs | 4430 µs | 231 µs | 173 µs |

With these profiles, `explore --scope decode` keeps PrepareMem on the GPU and
recommends implementing ComputeRel and Retrieval (and, by a small modeled
margin, ApplyMem) on the U55C. This is iteration 2 of Fig. 6. The U55C kernel
deployed for it is the int8 indexer (`precision="int8"`). `tools/report.py`
picks its plans from the board profiles. `strategies/dsa.mi210_u55c.json` holds
the GPU-only plan of the int16 pipeline.

## Remaining milestones

- **P2P.** The U55C shell on the cluster has the P2P BAR disabled, so
  GPU<->FPGA data moves by DMA through host memory. Enabling it takes an
  administrator and a reboot.
- **MemAgent.** Its GPU-FPGA mapping needs an LLM decoder on the FPGA, which
  the kernel library does not have yet.
- **Multi-device DF.** The 2-FPGA MoE deployment runs its two halves one
  after the other on one board.
