#!/bin/bash
# Phase timing of DF wrappers on the board (HETEROLLM_XRT_VERBOSE): run inside a board allocation,
#   srun --jobid=<board job> --overlap bash toolchain/tools/board_diag.sh   (from the repo root)
set -o pipefail
ROOT=$(pwd)
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
PY=$HOME/miniconda3/bin/python
DEV=$(/opt/public/util/xrt_device_info 2>/dev/null | awk '/^Device [0-9]+:/{d=$2; sub(":", "", d)} /name: xilinx_u55c/{print d; exit}')
export HETEROLLM_XRT_DEVICE=${HETEROLLM_XRT_DEVICE:-${DEV:-0}}
WT=/scratch/$USER/hldiag.${SLURM_JOB_ID:-0}.$$
mkdir -p /scratch/$USER && git -C "$ROOT" worktree add --detach "$WT" HEAD >/dev/null 2>&1
cd "$WT/toolchain" && make -j8 HIP=1 TAPA=1 python PYTHON=$PY >/dev/null 2>&1 || { echo BUILD FAILED; exit 1; }
K=$ROOT/kernels
LOG=$ROOT/toolchain/build/onboard/diag.${SLURM_JOB_ID:-0}
FUSED="map:prepare_mem=dense,compute_rel+retrieval=df,apply_mem=dense"
d() {  # pipeline params sweep xclbin
  echo "=== $1 $3"
  HETEROLLM_XRT_VERBOSE=1 $PY tools/profile_pipeline.py --pipeline $1 --param "$2,indexer=fpga" --devices dense=hip,df=tapa,bitstream=$4 \
      --plans "$FUSED" --sweep "$3" --repeat 5 --warmup 1 --memory-repeat 1 --out "$LOG.$1.json" > "$LOG.$1" 2>&1
  grep -E "^(lserve|seer|dsa):|mi210\+u55c" "$LOG.$1" | tail -8; grep -E "Error|error|Traceback" "$LOG.$1" | tail -5
}
d lserve head_dim=128,page_size=16,top_k=64 seq_len=65536 $K/lserve/lserve_bound_top.xclbin
d seer_topk head_dim=128,d_gate=128,block_size=64,top_k=32,variant=int seq_len=16384 $K/seerattention/seer_topk_hl.xclbin
d seer_threshold head_dim=128,d_gate=128,block_size=64,variant=int,int_threshold=2000 seq_len=16384 $K/seerattention/seer_threshold_hl.xclbin
git -C "$ROOT" worktree remove --force "$WT"
