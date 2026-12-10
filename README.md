# HeteroLLM
**WIP: the software framework is complete; hardware backends are being brought up kernel by kernel.**

HeteroLLM is a framework for fine-grained disaggregated LLM inference across
dense, compute-centric units (GPUs, Tensor engines) and dataflow, SRAM-centric
units (FPGAs, LPUs, GPSIMD engines, wafer-scale engines). It implements the
three components of the DAC'27 paper:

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

## Project Structure

```text
.
├── toolchain/                  # the HeteroLLM framework (see toolchain/README.md)
│   ├── frontend/include/       # C++ development interface: data types, stages, compose_pipe, perf counters
│   ├── runtime/                # strategy database, scheduler, registry, pybind11 core
│   ├── library/                # kernel library: dsa, lserve, seer, bm25_rag, hmt, engram, moe (+ hip/, fpga/ wrappers)
│   ├── python/heterollm/       # `import heterollm as hl`, PyTorch wrapper, explorer, hardware profiles
│   ├── tools/                  # code injection + hl_count performance counting
│   ├── backend/                # P2P handler and BM25 launchers (hardware milestones)
│   ├── rag_test/               # BM25/RAG experiment harness
│   ├── examples/  tests/
├── kernels/                    # FPGA (TAPA/Vitis HLS) and GPU kernels per method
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

On the VAST cluster, build and test on a compute node (`srun -c8 --mem=16G
--pty bash`). Request accelerators with a single list, e.g.
`--gpus=mi210:1,u55c:1`.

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

## Hardware And Software Requirements

The framework itself needs only a C++17 compiler, GNU make and Python with
`numpy`, `pybind11` and `pytest`; devices are emulated by default. The
heterogeneous hardware stack targets:

- Xilinx Alveo U55C with platform `xilinx_u55c_gen3x16_xdma_3_202210_1`, plus
  XRT, Vitis/Vitis HLS and TAPA
- AMD ROCm/HIP on MI210-class GPUs
- AWS F2 + G6E instances and AWS Trainium (NKI) for the other integration
  levels

Several Makefiles under `kernels/` and `p2p_comm/` assume install paths such as
`/opt/xilinx/xrt`, `/opt/rocm` or a TAPA environment. Adjust the corresponding
variables (`XILINX_XRT`, `XILINX_VITIS`, `ROCM_PATH`, ...) for other machines.

### RAG Prototype

```bash
cd toolchain/rag_test
pip install -r requirements.txt
python rag_pipeline.py --mode simple --question "What is machine learning?"
make && make csim          # BM25 loader tests; `make run_xrt` with a BM25 .xclbin
```

### FPGA-GPU P2P Transfer

```bash
cd p2p_comm/u55c_rocm_p2p
source env.sh
make simple
./p2p_simple --fpga 81:00.1 --gpu 0 --size 64
```

This creates XRT P2P buffers on the FPGA and registers them with ROCm, so GPU
kernels can read and write FPGA HBM over PCIe. `p2p_comm/python_api` exposes
the same operations to Python as `heteromem_p2p`.

## Kernel Families

| Directory | Description |
| --- | --- |
| `kernels/bm25` | FPGA BM25 top-k indexer and testbench artifacts. |
| `kernels/seerattention` | SeerAttention threshold and token-budget indexers. |
| `kernels/lserve` | LServe indexer variants, including long-context versions. |
| `kernels/moe` | DeepSeek-style MoE FPGA kernels, int8 decode variants, and TileLang GPU experiments. |
| `kernels/deepseek_engram` | Engram-style GPU-FPGA heterogeneous execution and DeepSeek V3 benchmarks. |
| `kernels/dsa_indexer` | DSA lightning-indexer FPGA kernels (vanilla and LUT) and HIP sparse-attention kernels. |

Most FPGA kernel directories use TAPA/Vitis build targets such as `csim`,
`hls`, or `xclbin`. Hardware synthesis targets can take hours.

## P2P Communication

`p2p_comm/u55c_rocm_p2p` demonstrates:

- FPGA-to-GPU reads from FPGA HBM.
- GPU-to-FPGA writes into FPGA P2P buffers.
- SpMV demos that consume FPGA-produced BM25 indices on the GPU.
- FPGA-side verification kernels for GPU-written data.

Typical system checks:

```bash
xbutil examine -d 81:00.1 --report platform
rocm-smi --showbus
lspci | grep -i xilinx
```

If true P2P registration fails, the demo can fall back to host-staged mapped
memory, which remains functional but has lower bandwidth.

## Development Notes

- Keep software changes covered by `make test` in `toolchain/`.
- Pair hardware changes with C-simulation before running long synthesis jobs.
- Do not assume default tool paths are portable; most Makefiles expose
  `XILINX_XRT`, `XILINX_VITIS`, `ROCM_PATH`, or related variables.
- Several `.xclbin` files are checked in as experiment artifacts; rebuilding
  them requires the matching platform and toolchain versions.
- The top-level license for this repository is not specified yet.

## More Documentation

- `toolchain/README.md`: development interface, deployment interface, explorer and runtime.
- `toolchain/rag_test/README.md`: BM25/RAG experiment usage.
- `p2p_comm/u55c_rocm_p2p/README.md`: FPGA-GPU P2P setup and troubleshooting.
- `p2p_comm/python_api/README.md`: pybind11 P2P API usage.
