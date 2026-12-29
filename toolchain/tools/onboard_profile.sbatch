#!/bin/bash
# On-board validation and profiling on an MI210 + U55C node (queued until both are free):
# hardware tests against the real bitstreams, then GPU vs FPGA profiles for the explorer.
#   sbatch toolchain/tools/onboard_profile.sbatch        (from the repo root)
#SBATCH -J hl-onboard
#SBATCH -p xrtb
#SBATCH --gpus=mi210:1,u55c:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 1-00:00:00
#SBATCH -o toolchain/build/onboard/%x.%j.out
set -o pipefail
ROOT=$(pwd)
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
PY=$HOME/miniconda3/bin/python
DSA_XCLBIN=$ROOT/kernels/dsa_indexer/indexer_kernel.xclbin
BM25_MANUAL_XCLBIN=$ROOT/kernels/bm25/indexer_bm25.xclbin
BM25_PRE_XCLBIN=$ROOT/kernels/bm25/bm25_pre_top.xclbin
# Prebuilt bitstreams whose kernel signature matches the current sources (xclbinutil --info);
# lserve_bound_top, seer_threshold_top, seer_*_hl, dsa_hl, hmt and engram come from tools/fpga_flow.sbatch.
ENGRAM_XCLBIN=$ROOT/kernels/deepseek_engram/engram.xclbin
MOE_XCLBIN=$ROOT/kernels/moe/moe_v1.xclbin
MOE_ROUTER_XCLBIN=$ROOT/kernels/moe/moe_router.xclbin
MOE_GFFN_XCLBIN=$ROOT/kernels/moe/moe_gffn.xclbin
declare -A BITS=(
  [HETEROLLM_LSERVE_LONG_BITSTREAM]=$ROOT/kernels/lserve/indexer_lserve_long_v2.xclbin
  [HETEROLLM_LSERVE_BITSTREAM]=$ROOT/kernels/lserve/lserve_bound_top.xclbin
  [HETEROLLM_SEER_TOPK_BITSTREAM]=$ROOT/kernels/seerattention/indexer_seer_token_budget.xclbin
  [HETEROLLM_SEER_THRESHOLD_BITSTREAM]=$ROOT/kernels/seerattention/seer_threshold_top.xclbin
  [HETEROLLM_SEER_TOPK_HL_BITSTREAM]=$ROOT/kernels/seerattention/seer_topk_hl.xclbin
  [HETEROLLM_SEER_THRESHOLD_HL_BITSTREAM]=$ROOT/kernels/seerattention/seer_threshold_hl.xclbin
  [HETEROLLM_ENGRAM_BITSTREAM]=$ROOT/kernels/deepseek_engram/engram.xclbin
  [HETEROLLM_HMT_BITSTREAM]=$ROOT/kernels/hmt/hmt.xclbin
  [HETEROLLM_DSA_HL_BITSTREAM]=$ROOT/kernels/dsa_indexer/dsa_hl.xclbin
  [HETEROLLM_DSA_HL8_BITSTREAM]=$ROOT/kernels/dsa_indexer/dsa_hl8.xclbin
  [HETEROLLM_LSERVE8_BITSTREAM]=$ROOT/kernels/lserve/lserve_bound8.xclbin
  [HETEROLLM_MOE_BITSTREAM]=$MOE_XCLBIN
  [HETEROLLM_MOE_ROUTER_BITSTREAM]=$MOE_ROUTER_XCLBIN
  [HETEROLLM_MOE_GFFN_BITSTREAM]=$MOE_GFFN_XCLBIN
)
OUT=${OUT:-$ROOT/toolchain/python/heterollm/profiles/measured}  # OUT=<dir>: write the profiles elsewhere
set -x
hostname; date
/opt/public/util/xrt_device_info 2>/dev/null || xbutil examine 2>/dev/null | head -30
# The allocated U55C is the one XRT device this job may open (the node's other boards belong
# to other jobs: "Operation not permitted"); the runtime and xbutil use its index / BDF.
DEV=$(/opt/public/util/xrt_device_info 2>/dev/null | awk '/^Device [0-9]+:/{d=$2; sub(":", "", d)} /name: xilinx_u55c/{print d; exit}')
export HETEROLLM_XRT_DEVICE=${HETEROLLM_XRT_DEVICE:-${DEV:-0}}
# Every FPGA buffer starts poisoned (0xff): a kernel that does not write its outputs fails the
# checks instead of returning what an earlier run left in HBM (same inputs, same addresses).
export HETEROLLM_XRT_POISON=1
echo "XRT device $HETEROLLM_XRT_DEVICE"
rocm-smi --showproductname | grep -i series
# Build from a snapshot of HEAD (edits while the job waits in the queue cannot break it).
WT=$(mkdir -p /scratch/$USER 2>/dev/null && echo /scratch/$USER || echo /tmp)/hlonboard.$SLURM_JOB_ID
git -C "$ROOT" worktree add --detach "$WT" HEAD
cd "$WT/toolchain"
make -j8 HIP=1 TAPA=1 build-hip-tapa/heterollm_tests PYTHON=$PY
make -j8 HIP=1 TAPA=1 python PYTHON=$PY

# Settled idle power of both devices (energy model of every GPU-FPGA plan).
# SKIP_TESTS=1: no idle/P2P/hardware-test steps; ONLY="dsa hmt": only those end-to-end profiles.
if [ -z "$SKIP_TESTS" ]; then
$PY tools/measure_idle.py --devices dense=hip,df=tapa,bitstream=$DSA_XCLBIN --out $OUT/idle.mi210_u55c.json \
    || echo "FAILED: idle power"

# 0. GPU <-> FPGA P2P: exact in both directions, measured bandwidth per size.
HETEROLLM_P2P_XCLBIN=$DSA_XCLBIN HETEROLLM_P2P_PROFILE=$OUT/p2p.mi210_u55c.json \
    timeout 20m ./build-hip-tapa/heterollm_tests -tc="hw: GPU<->FPGA P2P*" --duration=true || echo "FAILED or TIMED OUT: P2P"

# 1. Native kernels on the board vs functional definitions.
export HETEROLLM_BITSTREAM=$DSA_XCLBIN HETEROLLM_BM25_MANUAL_BITSTREAM=$BM25_MANUAL_XCLBIN
[ -f "$BM25_PRE_XCLBIN" ] && export HETEROLLM_BM25_BITSTREAM=$BM25_PRE_XCLBIN
# A missing bitstream leaves its variable unset and its test runs the kernel in C simulation
# instead (a pass there says nothing about the board): say so loudly.
for V in "${!BITS[@]}"; do
  if [ -f "${BITS[$V]}" ]; then export $V="${BITS[$V]}"; else echo "MISSING BITSTREAM ($V): ${BITS[$V]} -- its hw test runs in C simulation"; fi
done
# One group at a time with a timeout: a bitstream that does not match its kernel can hang the board.
TCS=("hw: HIP*" "hw: native HIP*" "hw: the U55C 64-head*" "hw: the U55C int8*" "hw: the U55C indexer*" "hw: U55C BM25*" "hw: the U55C LServe*" "hw: the U55C SeerAttention*" "hw: U55C SeerAttention HeteroLLM*" \
     "hw: the U55C HMT*" "hw: the U55C DeepSeek Engram*" "hw: the U55C MoE*" "hw: the U55C grouped expert FFN*" "hw: the expert-split*")
[ -n "$TESTS" ] && IFS=';' read -ra TCS <<< "$TESTS"  # TESTS="pattern;pattern": only those groups
for TC in "${TCS[@]}"; do
  echo "=== $TC"
  timeout 30m ./build-hip-tapa/heterollm_tests -tc="$TC" --duration=true || echo "FAILED or TIMED OUT: $TC"
done
fi

# 2. End to end per application (paper Table III): the GPU-only plan and the GPU-FPGA plan on
#    this node, P2P on, measured energy; one ProfileDB per application ($OUT/<name>.mi210_u55c.json).
#    --check: every sweep point of the GPU-FPGA plan is compared with the functional definitions
#    run on the host (retrieved ids, outputs); a mismatch prints CHECK FAILED.
FUSED="map:prepare_mem=dense,compute_rel+retrieval=df,apply_mem=dense"
e2e() {  # name pipeline params sweep xclbin [fpga plan] [extra args]; IDX=<indexer> (default fpga) for the FPGA plan
  local name=$1 pipe=$2 par=$3 sw=$4 xb=$5 plan=${6:-$FUSED}
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]]; then return; fi
  echo "=== $name ($(date))"
  if [ -z "$GPU_SKIP" ]; then
    $PY tools/profile_pipeline.py --pipeline $pipe --param "$par" --devices dense=hip --plans dense --sweep "$sw" \
        --energy 5 --memory-repeat 1 --out $OUT/$name.mi210_u55c.json "${@:7}" || echo "FAILED: $name GPU"
  fi
  [ -f "$xb" ] || { echo "SKIP $name FPGA: no $xb"; return; }
  $PY tools/profile_pipeline.py --pipeline $pipe --param "$par,indexer=${IDX:-fpga}" --devices dense=hip,df=tapa,bitstream=$xb \
      --plans "$plan" --sweep "$sw" --energy 5 --memory-repeat 1 --check --out $OUT/$name.mi210_u55c.json "${@:7}" \
      || echo "FAILED: $name FPGA"
}
K=$ROOT/kernels
e2e dsa            dsa d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048 seq_len=8192,32768,131072,524288 \
                   $K/dsa_indexer/dsa_hl.xclbin "" --env batch=1
# int8 indexers: the GPU-FPGA plan only (the GPU-only plan is the int16 baseline above)
GPU_SKIP=1 e2e dsa_int8 dsa d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048,precision=int8 seq_len=8192,32768,131072,524288 \
                   $K/dsa_indexer/dsa_hl8.xclbin "" --env batch=1
GPU_SKIP=1 e2e lserve_int8 lserve head_dim=128,page_size=16,top_k=64,precision=int8 seq_len=16384,65536,262144,1048576 \
                   $K/lserve/lserve_bound8.xclbin
e2e dsa_manual16   dsa d_latent=512,d_index=128,index_heads=16,heads=16,top_k=2048 seq_len=8192,32768,131072 \
                   $K/dsa_indexer/indexer_kernel.xclbin "" --env batch=1
e2e lserve         lserve head_dim=128,page_size=16,top_k=64 seq_len=16384,65536,262144,1048576 $K/lserve/lserve_bound_top.xclbin
e2e lserve_maxdot  lserve head_dim=128,top_k=64,variant=maxdot seq_len=16384,65536,131072 $K/lserve/indexer_lserve_long_v2.xclbin
e2e seer_topk      seer_topk head_dim=128,d_gate=128,block_size=64,top_k=32,variant=int seq_len=16384,65536,262144 \
                   $K/seerattention/seer_topk_hl.xclbin
e2e seer_threshold seer_threshold head_dim=128,d_gate=128,block_size=64,variant=int,int_threshold=2000 seq_len=16384,65536,262144 \
                   $K/seerattention/seer_threshold_hl.xclbin
e2e seer_topk_manual      seer_topk head_dim=128,d_gate=128,block_size=64,top_k=32,variant=int,fpga_kernel=manual seq_len=16384,65536,262144 \
                   $K/seerattention/indexer_seer_token_budget.xclbin
e2e seer_threshold_manual seer_threshold head_dim=128,d_gate=128,block_size=64,variant=int,int_threshold=2000,fpga_kernel=manual seq_len=16384,65536,262144 \
                   $K/seerattention/seer_threshold_top.xclbin
e2e bm25_rag       bm25_rag top_k=16 num_docs=100000,1000000,4000000 $BM25_PRE_XCLBIN
e2e bm25_manual    bm25_rag top_k=16,variant=manual num_docs=100000,1000000,4000000 $BM25_MANUAL_XCLBIN
e2e bm25_rerank    bm25_rerank top_k=32,rerank_keep=4 num_docs=100000,1000000 $BM25_PRE_XCLBIN
e2e hmt            hmt d_model=4096,d_key=128,segment_len=512 num_memories=1024,8192,65536 $K/hmt/hmt.xclbin
# Engram: 2 s of warm-up (after the host check of 1024 tokens, the next ~0.4 s of FPGA calls take
# twice as long: the default 0.25 s fits 10 of them, and they reach the timed median)
e2e engram         engram variant=deepseek tokens=16,128,1024 $ENGRAM_XCLBIN "" --warmup-seconds 2
# MoE: router + top-k on the FPGA, expert FFNs on the GPU (report.py's 32 resident experts)
IDX=fpga_router e2e moe moe resident=32 tokens=1,16,128,512 $MOE_ROUTER_XCLBIN
# router + top-k + expert FFNs on the FPGA (8 resident experts, tokens routed to them)
e2e moe_ffn        moe resident=8,route_to_resident=1 tokens=1,16,128 $MOE_XCLBIN \
                   "map:prepare_mem=dense,compute_rel+retrieval+apply_mem=df"
# Many tokens a step: the expert FFNs split between the GPU's grouped kernel and the U55C's
# (ffn=split, moe_gffn.xclbin), and the GPU's grouped kernel alone (ffn=grouped, an ablation);
# report.py's split table ($OUT/moe_split / moe_grouped.mi210_u55c.json)
if [ -z "$ONLY" ] || [[ " $ONLY " == *" moe_split "* ]]; then
  for F in split grouped; do
    echo "=== moe_$F ($(date))"
    $PY tools/profile_pipeline.py --pipeline moe --param resident=32,ffn=$F --devices dense=hip,df=tapa,bitstream=$MOE_GFFN_XCLBIN \
        --plans dense --sweep tokens=16,128,512 --energy 5 --memory-repeat 1 --check --out $OUT/moe_$F.mi210_u55c.json \
        || echo "FAILED: moe_$F"
  done
fi
date
git -C "$ROOT" worktree remove --force "$WT"
