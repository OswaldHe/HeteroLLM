# HeteroLLM

HeteroLLM is a framework for fine-grained disaggregated LLM inference across
dense, compute-centric units (GPUs, Tensor engines) and dataflow, SRAM-centric
units (FPGAs, LPUs, GPSIMD engines, wafer-scale engines). It implements the
three components of the HeteroLLM paper (see [Citation](#citation)):

1. **Memory Processing Pipeline (MPP) interface.** Disaggregation is
   expressed as four typed stages. A C++ development interface performs
   static and dynamic type and location checking, and a Pythonic deployment
   interface (`hl.load`, `read_memory`, `forward`) plugs pipelines into
   serving frameworks.
2. **Modeling- and profiling-guided explorer.** Per-stage roofline models,
   code-injected performance counting, interconnect models and real-system
   profiles feed an exhaustive or MILP search over stage and data mappings.
   The explorer recommends which kernels to implement, when to fuse, and the
   optimal mapping for each input environment.
3. **Input- and system-aware runtime.** A dispatch strategy database and a
   scheduler switch mappings as sequence length or batch size changes, and a
   unified runtime with dense, dataflow and communication handlers executes
   them.

```text
Memory -> PrepareMem -> MemoryIndex -> ComputeRel(+InputQuery) -> Score
       -> Retrieval -> RetIndex | RetMemory -> ApplyMem(+Memory, InputQuery) -> Output
```

The framework runs on an AMD MI210 + Xilinx Alveo U55C node. Every pipeline
has native HIP kernels, and the U55C kernels listed below are wrapped as
dataflow stages. Every FPGA stage profiled on the board is checked against the
functional definition running on the host.

## Project Structure

```text
.
├── toolchain/                  # the HeteroLLM framework (see toolchain/README.md)
│   ├── frontend/include/       # C++ development interface: data types, stages, compose_pipe, perf counters
│   ├── runtime/                # strategy database, scheduler, token-stream scheduling, registry, pybind11 core
│   ├── library/                # kernel library: dsa, lserve, seer, bm25_rag, hmt, engram, moe
│   │   ├── hip/                #   MI210 kernels (dense handler)
│   │   └── fpga/               #   U55C wrappers: TAPA simulation or XRT with an .xclbin (dataflow handler)
│   ├── python/heterollm/       # `import heterollm as hl`, PyTorch wrapper, explorer, profiles, strategies
│   ├── tools/                  # counting, profiling, FPGA build flows, on-board runs, results report
│   ├── tests/                  # cpp/ (doctest), python/ (pytest), hw/ (native kernels vs definitions)
│   ├── backend/  rag_test/  examples/
├── kernels/                    # FPGA kernels (TAPA/Vitis HLS) per method, their bitstreams, RapidStream configs
├── p2p_comm/                   # U55C <-> MI210 P2P demos and pybind11 P2P API
├── aws_ec2_ena/                # AWS F2 + G6E experiment artifacts
└── README.md
```

## Quick Start

```bash
cd toolchain
make PYTHON=$(which python)          # needs a C++17 compiler; Python with numpy, pybind11, pytest
make test PYTHON=$(which python)     # C++ (doctest) + Python (pytest) unit tests
```

Without accelerators, every device is emulated and each stage runs its
functional definition. On the VAST cluster, build and test on a compute node
(`srun -c8 --mem=16G --pty bash`), not on the head node.

**Deploy a pipeline:**

```python
import heterollm as hl
m = hl.load("dsa", top_k=2048)                # follows the strategy database for this system
m.read_memory(c_kv)                            # latent KV cache [B, L, d_latent]
out = m.forward((q_index, w_index, q_attn))    # int16 index query, head weights, attention query
```

**Develop a pipeline:** derive data types and stages, then compose and place them.

```cpp
struct Keys : heterollm::MemoryIndex<int16_t> {};
struct Scorer : heterollm::ComputeRel<Keys, MyQuery, MyScore> {
    void run_ref_kernel(const Keys& k, const MyQuery& q, MyScore& s) override { /* functional definition */ }
    void run_df_kernel(const Keys& k, const MyQuery& q, MyScore& s) override { /* FPGA/LPU kernel */ }
};
auto pipe = heterollm::compose_pipe(prep, scorer, topk, apply);   // static type checking
pipe.apply_plan(plan);                                             // location checking
```

**Explore mappings:**

```bash
export PYTHONPATH=toolchain/python HETEROLLM_HL_COUNT=toolchain/build/hl_count
python -m heterollm.explorer explore  --pipeline dsa --system mi210_u55c --env seq_len=65536 --scope decode
python -m heterollm.explorer strategy --pipeline dsa --system mi210_u55c --sweep seq_len=4096:1048576:x2 --scope decode
python -m heterollm.explorer project  --pipeline dsa --systems rubin_groq3x8,trn2x16_wse3 --sweep seq_len=262144,524288,1048576
```

See `toolchain/README.md` for the full development, deployment, explorer and
runtime documentation.

## Running on the MI210 + U55C

Allocate both devices in one job, then build with the HIP and TAPA backends:

```bash
srun -p xrtb --gpus=mi210:1,u55c:1 -c8 --mem=48G --pty bash
cd toolchain
make HIP=1 TAPA=1 PYTHON=$(which python)          # objects in build-hip-tapa/
```

**Check a kernel on the board** against its functional definition. Each FPGA
test takes its bitstream from an environment variable (table below); without
one, it runs the kernel in TAPA software simulation instead.

```bash
HETEROLLM_DSA_HL8_BITSTREAM=$PWD/../kernels/dsa_indexer/dsa_hl8.xclbin \
    ./build-hip-tapa/heterollm_tests -tc="hw: the U55C int8 indexer*"
./build-hip-tapa/heterollm_tests -tc="hw: native HIP*"    # GPU kernels
```

**Run a pipeline on the GPU and the FPGA** with the profiler. It measures
latency and board power, and with `--check` it compares every output with the
host's. From Python, `hl.load(..., devices={"dense": "hip", "df": "tapa",
"bitstream": ...})` installs the same devices.

```bash
python tools/profile_pipeline.py --pipeline dsa \
    --param "d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048,precision=int8,indexer=fpga" \
    --devices dense=hip,df=tapa,bitstream=$PWD/../kernels/dsa_indexer/dsa_hl8.xclbin \
    --plans "map:prepare_mem=dense,compute_rel+retrieval=df,apply_mem=dense" \
    --sweep seq_len=8192,32768 --env batch=1 --energy 5 --check --out dsa_int8.json
```

**Profile every workload and report the results.** These two steps produce
the performance table below:

```bash
sbatch toolchain/tools/onboard_profile.sbatch       # from the repo root: hw tests, then GPU-only and GPU-FPGA profiles
cd toolchain && PYTHONPATH=python HETEROLLM_HL_COUNT=build/hl_count python tools/report.py
```

- `onboard_profile.sbatch` writes `python/heterollm/profiles/measured/<workload>.mi210_u55c.json`.
  `ONLY="dsa_int8 hmt"` limits it to some workloads, and `SKIP_TESTS=1` skips the hardware tests.
- `report.py` runs the explorer on those profiles. For each input size it
  prints the mapping it deploys, the latency and energy, and the speedup and
  energy reduction over GPU-only.

**Schedule tokens that arrive over time.** `runtime/stream.h` runs a pipeline
on queries that arrive one by one, such as decode tokens of independent
requests. It processes them in groups as they come, instead of waiting for one
batch. `hl_stream` applies it to the MoE layer and compares three policies on
the board:
- **GPU-only:** continuous batching on the GPU.
- **Static:** each group's router goes to the faster unit, one unit at a time.
- **Dynamic:** the FPGA routes arrived tokens while the GPU runs the expert
  FFNs of earlier groups.

Modifiers on a policy name change it. `+grouped` uses the expert-grouped FFN,
and `+reuse` builds GPU groups by shared experts. `+cap64` caps a GPU group at
64 tokens, and `+wait500` holds a small group for up to 500 µs while more
tokens are routed. An example: `--policies dense_only,dynamic+grouped+cap64`.

```bash
make HIP=1 TAPA=1 stream
HETEROLLM_XRT_DEVICE=<n> ./build-hip-tapa/hl_stream --tokens 128 --resident 32 \
    --bitstream $PWD/../kernels/moe/moe_router.xclbin --arrival burst,poisson:100 \
    --policies dense_only,dynamic+grouped+cap64 --out moe_stream.json
```

`--arrival` takes a burst (every token at once) or a Poisson stream with the
given mean gap in µs. `HETEROLLM_XRT_DEVICE` is the U55C's XRT device index.

With `--ffn-bitstream` instead of `--bitstream`, the U55C runs the grouped
expert FFN kernel instead of the router (the board holds one bitstream at a
time), and the router stays on the GPU. `+split` then runs each group's
expert FFNs split between the GPU and the U55C (it implies `+grouped`):

```bash
HETEROLLM_XRT_DEVICE=<n> ./build-hip-tapa/hl_stream --tokens 512 --resident 32 \
    --ffn-bitstream $PWD/../kernels/moe/moe_gffn.xclbin --arrival burst,poisson:50 \
    --policies dense_only,dense_only+grouped,dense_only+split --out moe_split_stream.json
```

## FPGA Kernels and Bitstreams

Each kernel is a fused ComputeRel+Retrieval stage, except MoE's router +
top-k + FFN kernel. Pass the parameters in the first column with
`indexer="fpga"` (unless the column names another `indexer`), and give the
bitstream through `devices={"df": "tapa", "bitstream": ...}` (or the test
variable). Clocks are the kernel clocks the bitstreams closed at. Paths are
under `kernels/`.

| Pipeline parameters | Kernel | Bitstream | Clock | Test variable `HETEROLLM_..._BITSTREAM` |
| --- | --- | --- | --- | --- |
| `dsa`, `precision="int8"` | `dsa8_indexer_top`: int8 lightning indexer, 4 key channels, exact top-2048 | `dsa_indexer/dsa_hl8.xclbin` | 230 MHz | `DSA_HL8` |
| `dsa`, `index_heads=16` (manual) | `indexer_top` | `dsa_indexer/indexer_kernel.xclbin` | 300 MHz | (`HETEROLLM_BITSTREAM`) |
| `lserve`, `precision="int8"` | `lserve_bound8_top`: int8 page bound, pages resident on chip | `lserve/lserve_bound8.xclbin` | 222 MHz | `LSERVE8` |
| `lserve` | `lserve_bound_top`: page bound over 16 channels | `lserve/lserve_bound_top.xclbin` | 268 MHz | `LSERVE` |
| `lserve`, `variant="maxdot"` (manual) | `indexer_top` | `lserve/indexer_lserve_long_v2.xclbin` | 277 MHz | `LSERVE_LONG` |
| `seer_topk`, `variant="int"` | `seer_topk_hl_top` | `seerattention/seer_topk_hl.xclbin` | 284 MHz | `SEER_TOPK_HL` |
| `seer_threshold`, `variant="int"` | `seer_threshold_hl_top` | `seerattention/seer_threshold_hl.xclbin` | 300 MHz | `SEER_THRESHOLD_HL` |
| `seer_topk`, `variant="int"`, `fpga_kernel="manual"` | `indexer_top` | `seerattention/indexer_seer_token_budget.xclbin` | 233 MHz | `SEER_TOPK` |
| `bm25_rag`, `bm25_rerank` | `bm25_pre_top`: precomputed TF-IDF, 16 document channels | `bm25/bm25_pre_top.xclbin` | 266 MHz | `BM25` |
| `bm25_rag`, `variant="manual"` | `indexer_top` | `bm25/indexer_bm25.xclbin` | 267 MHz | `BM25_MANUAL` |
| `hmt` | `hmt_recall_top`: cross-attention + soft recall | `hmt/hmt.xclbin` | 155 MHz | `HMT` |
| `engram`, `variant="deepseek"` | `engram_fpga_top`: n-gram hash + table gather + int16 KV projection | `deepseek_engram/engram.xclbin` (`rapidstream_flow.sbatch`, `KERNEL=engram`) | 226 MHz | `ENGRAM` |
| `moe`, `indexer="fpga_router"` | `moe_router_top`: int16 router scores over 16 key channels + grouped top-8 (expert FFNs on the GPU) | `moe/moe_router.xclbin` | 231 MHz | `MOE_ROUTER` |
| `moe` | `moe_fpga_top`: router + top-k + expert FFNs (fused 3 stages) | `moe/moe_v1.xclbin` | 300 MHz | `MOE` |
| `moe`, `ffn="split"` (default `indexer`: the router on the GPU) | `moe_gffn_top`: grouped int16 expert FFNs, 16 lanes, each pass reads one expert's weights once for up to 4 tokens | `moe/moe_gffn.xclbin` | 193 MHz | `MOE_GFFN` |

"Manual" rows are the manual GPU-FPGA deployments the paper compares against.
On the board, the manual BM25 and Seer top-k kernels match their definitions
only at the smallest size (100K documents, 16K tokens). The manual
LServe-long kernel returns wrong ids.

## Performance Compared to GPU-only

Results on one MI210 + U55C node (`tools/report.py`), for one decode step at
batch 1. HeteroLLM is the mapping the explorer deploys; GPU-only runs every
stage on the MI210. Stage latencies are measured on their devices, and
energy includes both boards' measured power. With P2P disabled on the card,
each FPGA stage moves its own data between FPGA HBM and host memory by DMA
(inside its measured time). The GPU copies around it cost 25 GB/s plus 5 µs
each, fitted to the board's end-to-end forward times. The
**SeerAttention-R** rows are the HeteroLLM paper's results (Figs. 8 and 9).

| Workload | Input size | GPU-only | HeteroLLM | Speedup | Energy reduction |
| --- | --- | --- | --- | --- | --- |
| DSA (int8 indexer on the FPGA) | 8K tokens | 264 µs | 180 µs | 1.46x | 2.16x |
| | 32K | 458 µs | 299 µs | 1.53x | 2.52x |
| | 128K | 1335 µs | 804 µs | 1.66x | 2.99x |
| | 512K | 4838 µs | 2847 µs | 1.70x | 3.19x |
| LServe (int8 page bound on the FPGA) | 16K tokens | 672 µs | 657 µs | 1.02x | 1.01x |
| | 64K | 683 µs | 656 µs | 1.04x | 1.02x |
| | 256K | 706 µs | 666 µs | 1.06x | 1.04x |
| | 1M | 763 µs | 683 µs | 1.12x | 1.08x |
| BM25-RAG | 100K documents | 432 µs | 226 µs | 1.91x | 3.32x |
| | 1M | 4081 µs | 1207 µs | 3.38x | 7.14x |
| | 4M | 16507 µs | 4475 µs | 3.69x | 8.14x |
| 2-stage RAG (BM25 + reranker) | 100K documents | 1039 µs | 823 µs | 1.26x | 1.39x |
| | 1M | 4724 µs | 1858 µs | 2.54x | 3.44x |
| HMT | 1K memories | 684 µs | 300 µs | 2.28x | 2.63x |
| | 8K | 4870 µs | 1136 µs | 4.29x | 4.97x |
| | 64K | 37993 µs | 7833 µs | 4.85x | 5.63x |
| SeerAttention-R top-k | 16K tokens | | | 1.05x | 1.10x |
| | 64K | | | 1.07x | 1.10x |
| | 256K | | | 1.05x | 1.12x |
| | 1M | | | 1.15x | 1.21x |
| SeerAttention-R threshold | 16K tokens | | | 1.06x | 1.11x |
| | 64K | | | 1.09x | 1.11x |
| | 256K | | | 1.12x | 1.13x |
| | 1M | | | 1.22x | 1.28x |
| Engram (DeepSeek) | 16 tokens | 314 µs | 233 µs | 1.35x | 3.04x |
| | 128 | 1992 µs | 1145 µs | 1.74x | 4.54x |
| | 1024 | 15453 µs | 7784 µs | 1.99x | 5.36x |
| MoE (router + top-k on the FPGA) | 1 token | 482 µs | 254 µs | 1.90x | 2.28x |
| | 16 | 2117 µs | 1878 µs | 1.13x | 1.21x |
| MoE (expert FFNs split between the GPU and the FPGA) | 128 tokens | 15950 µs | 6935 µs | 2.30x | 2.69x |
| | 512 | 61252 µs | 16425 µs | 3.73x | 4.26x |

- **DSA and LServe:** the FPGA stage is the int8 indexer (`precision="int8"`)
  and returns exactly the ids of the int8 definition. The GPU-only baseline
  runs the int16 indexer.
- **SeerAttention-R:** the GPU's block-sparse attention takes 97% of a
  top-k step with this repository's GPU kernels. Even a zero-cost FPGA stage
  therefore gains at most 1.03x for top-k; for threshold the cap is 1.19x /
  1.07x / 1.01x at 16K / 64K / 256K tokens. Without P2P, each FPGA call also
  moves the query and the ids by DMA (about 14 µs each). On the board, top-k
  measures 1.00–1.01x and threshold 1.03x / 1.01x / 1.00x.
- **Engram:** the FPGA hashes the n-grams, gathers the table rows and
  projects them into keys and values (int16) with the projection weights
  resident on chip. Each of its 8 engines sums its products in DSP cascades.
  The 1024-token projections (20 MB) return in windows, each overlapping the
  run of the next.
- **MoE:** the router table (256 experts x 7168) is prepared once and stays
  in FPGA HBM. Per step, the FPGA scores the tokens' int16 hidden states and
  returns the 8 selected experts and their weights. The GPU runs the expert
  FFNs. From 128 tokens the expert FFNs dominate the step, and HeteroLLM
  splits them between the two boards instead (`ffn="split"`, the router on
  the GPU). Both run grouped FFNs: each reads an expert's weights (88 MB)
  once for all the tokens that selected it, where the recorded GPU FFN reads
  them once per (token, expert) pair. The FPGA takes the experts that save
  the GPU the most time per pass of 4 tokens, as long as that shortens the
  slower side, and only its tokens' hidden states move. Each call corrects
  both sides' cost models by their measured times. With the GPU-only
  baseline also running the grouped FFN (`tools/report.py` prints this
  ablation), the split is 1.16x / 1.10x faster at 128 / 512 tokens. The
  kernel that runs router, top-k and FFNs on the FPGA streams each selected
  expert's weights per token, so it is slower than the GPU at every size.

### MoE With Tokens Arriving Over Time

The rows below come from `hl_stream` on the board, with 32 resident experts. Each
cell gives the time for all tokens to finish (makespan) and the mean latency
per token, from arrival to output. Every policy's outputs match one full GPU
batch, with identical expert selections.
- **GPU-only:** continuous batching with the recorded GPU kernels.
- **HeteroLLM:** the FPGA routes up to 16 arrived tokens at a time while the
  GPU runs the expert FFNs of tokens routed earlier, in groups of up to 64.
  The GPU uses the expert-grouped FFN (`ffn="grouped"`). It reads each expert's
  weights (88 MB) once for all the group's tokens that selected it. The recorded
  FFN reads them once per (token, expert) pair. The routing is known as soon
  as a token arrives, so the scheduler can group tokens by shared experts. When
  a burst arrives while the FPGA is busy, the GPU routes the backlog itself.

| Tokens | Arrival | GPU-only | HeteroLLM | Makespan speedup | Mean latency reduction |
| --- | --- | --- | --- | --- | --- |
| 128 | burst | 14.6 / 14.6 ms | 8.6 / 7.6 ms | 1.69x | 1.91x |
| | Poisson, 50 µs gap | 16.2 / 8.7 ms | 9.5 / 3.1 ms | 1.71x | 2.79x |
| | Poisson, 100 µs | 17.2 / 4.9 ms | 12.9 / 1.16 ms | 1.33x | 4.21x |
| | Poisson, 150 µs | 19.8 / 2.4 ms | 18.5 / 0.73 ms | 1.07x | 3.24x |
| | Poisson, 300 µs | 36.6 / 1.07 ms | 36.0 / 0.49 ms | 1.02x | 2.19x |
| 512 | burst | 56.5 / 56.5 ms | 18.9 / 17.8 ms | 2.98x | 3.17x |
| | Poisson, 50 µs | 59.5 / 29.0 ms | 29.5 / 5.0 ms | 2.02x | 5.79x |
| | Poisson, 100 µs | 62.0 / 11.8 ms | 51.2 / 1.18 ms | 1.21x | 10.00x |
| | Poisson, 150 µs | 77.5 / 2.7 ms | 75.9 / 0.72 ms | 1.02x | 3.73x |
| | Poisson, 300 µs | 151.9 / 1.06 ms | 151.5 / 0.47 ms | 1.00x | 2.27x |

Most of the makespan gain comes from the grouped FFN; at light load the
makespan is set by the arrivals. Suppose the GPU-only baseline also runs the
grouped FFN (`tools/report.py` prints this ablation):
- With Poisson arrivals, HeteroLLM still cuts the mean latency 1.3–2.2x and
  the makespan by up to 1.17x. Its tokens are routed off the GPU as they
  arrive, and the GPU starts each group sooner.
- For a burst, one GPU batch of every token shares experts most and is
  10–11% faster.

The next rows run the U55C's grouped expert FFN kernel instead of the router
(`hl_stream --ffn-bitstream`, `dense_only+split`). As in GPU-only, the GPU
batches the tokens that have arrived and routes them. Each batch's expert
FFNs are then split between the GPU and the FPGA as in the decode step
above. GPU-only is measured again in the same run. Cells give makespan /
mean latency, the median of 5 runs.

| Tokens | Arrival | GPU-only | HeteroLLM | Makespan speedup | Mean latency reduction |
| --- | --- | --- | --- | --- | --- |
| 128 | burst | 15.8 / 15.8 ms | 6.8 / 6.8 ms | 2.32x | 2.32x |
| | Poisson, 50 µs gap | 17.3 / 9.3 ms | 10.2 / 3.9 ms | 1.69x | 2.36x |
| | Poisson, 100 µs | 18.7 / 6.1 ms | 14.2 / 2.4 ms | 1.32x | 2.53x |
| | Poisson, 150 µs | 20.6 / 3.0 ms | 19.4 / 1.7 ms | 1.06x | 1.76x |
| 512 | burst | 60.5 / 60.5 ms | 15.7 / 15.7 ms | 3.87x | 3.87x |
| | Poisson, 50 µs | 63.1 / 33.4 ms | 30.5 / 6.2 ms | 2.07x | 5.36x |
| | Poisson, 100 µs | 65.8 / 14.5 ms | 52.3 / 2.4 ms | 1.26x | 5.97x |
| | Poisson, 150 µs | 78.2 / 3.4 ms | 76.7 / 1.7 ms | 1.02x | 1.99x |

Against GPU-only with the grouped FFN (the ablation in `tools/report.py`),
the split is 1.21x / 1.16x faster for a burst of 128 / 512 tokens, and cuts
the mean latency 1.12x / 1.61x with tokens arriving 50 µs apart. At light
load (150 µs apart) the groups are small and the makespan is set by the
arrivals; the split's mean latency is then 5–7% higher than the GPU's
grouped FFN alone.

Tokens of one request tend to pick the same experts. `hl_stream --requests 32
--locality 0.7` gives each request a topic that its tokens' hidden states
share: two tokens of a request then pick 2.9 of their 8 experts in common,
against 0.4 across requests. In `reuse` mode, the scheduler builds each GPU
group from the oldest routed token and the tokens that share its experts. It
then adds the experts most queued tokens share, and lets any token whose
experts the group already loads ride along past the group size. This cuts
the expert weight reads by up to 9% (190 to 173 for 512 tokens arriving
50 µs apart) but does not lower the latency. With 32 resident experts and
about one resident expert per token, a group of 64 tokens already loads most
of them, and at lighter load the GPU is not saturated. Against GPU-only,
HeteroLLM gives the same gains as without locality: makespan 3.10x / 2.08x
and mean latency 3.31x / 6.56x for a burst / 50 µs arrivals of 512 tokens
(`tools/report.py`).

## Building FPGA Kernels

Board-free flows run as batch jobs from the repo root:

```bash
sbatch --export=ALL,KERNEL=bm25-pre  toolchain/tools/fpga_flow.sbatch        # TAPA HLS -> RTL cosim -> v++ link
sbatch --export=ALL,KERNEL=lserve8   toolchain/tools/rapidstream_flow.sbatch # RapidStream floorplan + implementation
sbatch --export=ALL,TC="hw: the U55C MoE*" toolchain/tools/csim_test.sbatch  # long TAPA software-simulation tests
```

- **Clock.** Link configs request 300 MHz. The Vitis shell scales the kernel
  clock down to what the implementation closes; `xclbinutil --info` reports
  it.
- **RapidStream.** Kernels that a plain link cannot route (one SLR crowded)
  go through `rapidstream_flow.sbatch`. It partitions the TAPA tasks over the
  U55C's 2 x 3 slots and pipelines the streams between slots; the configs are
  in `kernels/rapidstream/`. The flow also applies `tools/rs_fix_global_fsm.py`
  to the generated .xo, which drives the global FSM's `ap_done`. Without it,
  every run after the first returns immediately.
- **Toolchain.** `tools/xilinx_env.sh` selects the Xilinx releases:
  - Vitis HLS 2024.2 (through TAPA) for HLS and co-simulation;
  - Vivado/Vitis 2026.1 for the link and implementation.

Synthesis and implementation take hours.

## GPU-FPGA P2P

With the card's P2P BAR enabled (sysfs `p2p_enable`), per-call DF buffers are
XRT p2p buffers registered with the GPU, so GPU↔FPGA transfers are single
DMAs. When the shell has P2P disabled, the runtime moves the same data by DMA
through host memory. `HETEROLLM_P2P=0|force` overrides the check. Either way,
`hw: GPU<->FPGA P2P*` checks both directions and measures bandwidth.

`p2p_comm/u55c_rocm_p2p` holds standalone demos:
- FPGA-to-GPU reads and GPU-to-FPGA writes;
- SpMV over FPGA-produced BM25 indices;
- FPGA-side verification of GPU-written data.

`p2p_comm/python_api` exposes the same operations to Python as
`heteromem_p2p`. Find the card's PCI address with
`/opt/public/util/xrt_device_info` or `xbutil examine`, then:

```bash
cd p2p_comm/u55c_rocm_p2p && source env.sh && make simple
./p2p_simple --fpga <bdf> --gpu 0 --size 64
```

## Hardware And Software Requirements

The framework itself needs only a C++17 compiler, GNU make and Python with
`numpy`, `pybind11` and `pytest`; devices are emulated by default. The
heterogeneous hardware stack targets:

- Xilinx Alveo U55C with platform `xilinx_u55c_gen3x16_xdma_3_202210_1`, plus
  XRT, Vitis/Vitis HLS, TAPA and RapidStream
- AMD ROCm/HIP on MI210-class GPUs
- AWS F2 + G6E instances and AWS Trainium (NKI) for the other integration
  levels

Several Makefiles under `kernels/` and `p2p_comm/` assume install paths such as
`/opt/xilinx/xrt`, `/opt/rocm` or a TAPA environment. Adjust the corresponding
variables (`XILINX_XRT`, `XILINX_VITIS`, `ROCM_PATH`, ...) for other machines.

## More Documentation

- `toolchain/README.md`: development interface, deployment interface, explorer, runtime and hardware backends.
- `toolchain/rag_test/README.md`: BM25/RAG experiment usage.
- `p2p_comm/u55c_rocm_p2p/README.md`: FPGA-GPU P2P setup and troubleshooting.
- `p2p_comm/python_api/README.md`: pybind11 P2P API usage.

## Citation

If you use HeteroLLM, please cite:

```bibtex
@misc{he2026heterollmefficientdeploymentframework,
      title={HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference},
      author={Zifan He and Rui Ma and Yang Wang and David Sun and Jason Cong},
      year={2026},
      eprint={2612.15731},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2612.15731}
}

@misc{he2026understandacceleratememoryprocessing,
      title={Understand and Accelerate Memory Processing Pipeline for Large Language Model Inference},
      author={Zifan He and Rui Ma and Yizhou Sun and Jason Cong},
      year={2026},
      eprint={2603.29002},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2603.29002}
}
```
