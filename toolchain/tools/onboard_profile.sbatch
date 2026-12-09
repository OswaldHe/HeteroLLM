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
# lserve_bound_top / seer_threshold_top come from tools/fpga_flow.sbatch.
ENGRAM_XCLBIN=$ROOT/kernels/deepseek_engram/engram.xclbin
MOE_XCLBIN=$ROOT/kernels/moe/moe_v1.xclbin
declare -A BITS=(
  [HETEROLLM_LSERVE_LONG_BITSTREAM]=$ROOT/kernels/lserve/indexer_lserve_long_v2.xclbin
  [HETEROLLM_LSERVE_BITSTREAM]=$ROOT/kernels/lserve/lserve_bound_top.xclbin
  [HETEROLLM_SEER_TOPK_BITSTREAM]=$ROOT/kernels/seerattention/indexer_seer_token_budget.xclbin
  [HETEROLLM_SEER_THRESHOLD_BITSTREAM]=$ROOT/kernels/seerattention/seer_threshold_top.xclbin
  [HETEROLLM_ENGRAM_BITSTREAM]=$ROOT/kernels/deepseek_engram/engram.xclbin
  [HETEROLLM_HMT_BITSTREAM]=$ROOT/kernels/hmt/hmt.xclbin
  [HETEROLLM_DSA_HL_BITSTREAM]=$ROOT/kernels/dsa_indexer/dsa_hl.xclbin
  [HETEROLLM_MOE_BITSTREAM]=$MOE_XCLBIN
)
OUT=$ROOT/toolchain/python/heterollm/profiles/measured
set -x
hostname; date
/opt/public/util/xrt_device_info 2>/dev/null || xbutil examine 2>/dev/null | head -30
rocm-smi --showproductname | grep -i series
# Build from a snapshot of HEAD (edits while the job waits in the queue cannot break it).
WT=$(mkdir -p /scratch/$USER 2>/dev/null && echo /scratch/$USER || echo /tmp)/hlonboard.$SLURM_JOB_ID
git -C "$ROOT" worktree add --detach "$WT" HEAD
cd "$WT/toolchain"
make -j8 HIP=1 TAPA=1 build-hip-tapa/heterollm_tests PYTHON=$PY
make -j8 HIP=1 TAPA=1 python PYTHON=$PY

# 0. GPU <-> FPGA P2P: exact in both directions, measured bandwidth per size.
HETEROLLM_P2P_XCLBIN=$DSA_XCLBIN HETEROLLM_P2P_PROFILE=$OUT/p2p.mi210_u55c.json \
    timeout 20m ./build-hip-tapa/heterollm_tests -tc="hw: GPU<->FPGA P2P*" --duration=true || echo "FAILED or TIMED OUT: P2P"

# 1. Native kernels on the board vs functional definitions.
export HETEROLLM_BITSTREAM=$DSA_XCLBIN HETEROLLM_BM25_MANUAL_BITSTREAM=$BM25_MANUAL_XCLBIN
[ -f "$BM25_PRE_XCLBIN" ] && export HETEROLLM_BM25_BITSTREAM=$BM25_PRE_XCLBIN
for V in "${!BITS[@]}"; do [ -f "${BITS[$V]}" ] && export $V="${BITS[$V]}"; done
# One group at a time with a timeout: a bitstream that does not match its kernel can hang the board.
for TC in "hw: HIP*" "hw: native HIP*" "hw: the U55C 64-head*" "hw: the U55C indexer*" "hw: U55C BM25*" "hw: the U55C LServe*" "hw: the U55C SeerAttention*" \
          "hw: the U55C HMT*" "hw: the U55C DeepSeek Engram*" "hw: the U55C MoE*"; do
  echo "=== $TC"
  timeout 30m ./build-hip-tapa/heterollm_tests -tc="$TC" --duration=true || echo "FAILED or TIMED OUT: $TC"
done

# 2. DSA, fused indexer (16 index heads as in the bitstream): GPU vs U55C.
P=d_latent=512,d_index=128,index_heads=16,heads=16,top_k=2048
SWEEP=seq_len=8192,32768,131072,524288
$PY tools/profile_pipeline.py --pipeline dsa --param $P,indexer=fused --devices dense=hip --plans dense \
    --sweep $SWEEP --out $OUT/dsa_fused16.mi210_u55c.json
$PY tools/profile_pipeline.py --pipeline dsa --param $P,indexer=fpga \
    --devices dense=hip,df=tapa,bitstream=$DSA_XCLBIN \
    --plans "map:prepare_mem=dense,compute_rel+retrieval=df,apply_mem=dense" \
    --sweep $SWEEP --out $OUT/dsa_fused16.mi210_u55c.json

# 3. BM25-RAG: GPU vs the precomputed (HeteroLLM) and manual U55C kernels.
DOCS=num_docs=100000,1000000,4000000
for V in precomputed manual; do
  $PY tools/profile_pipeline.py --pipeline bm25_rag --param top_k=16,variant=$V,indexer=fused --devices dense=hip \
      --plans "map:prepare_mem=dense,compute_rel+retrieval=dense,apply_mem=dense" --memory-repeat 1 \
      --sweep $DOCS --out $OUT/bm25_$V.mi210_u55c.json || true
  XB=$BM25_PRE_XCLBIN; [ $V = manual ] && XB=$BM25_MANUAL_XCLBIN
  [ -f "$XB" ] && $PY tools/profile_pipeline.py --pipeline bm25_rag --param top_k=16,variant=$V,indexer=fpga \
      --devices dense=hip,df=tapa,bitstream=$XB \
      --plans "map:prepare_mem=dense,compute_rel+retrieval=df,apply_mem=dense" --memory-repeat 1 \
      --sweep $DOCS --out $OUT/bm25_$V.mi210_u55c.json
done

# 4. Engram (variant=deepseek, the kernel's tables): GPU only vs the paper's GPU-FPGA plan.
P=variant=deepseek
TOK=tokens=16,128,1024
$PY tools/profile_pipeline.py --pipeline engram --param $P --devices dense=hip --plans dense \
    --sweep $TOK --out $OUT/engram_deepseek.mi210_u55c.json || true
$PY tools/profile_pipeline.py --pipeline engram --param $P,indexer=fpga \
    --devices dense=hip,df=tapa,bitstream=$ENGRAM_XCLBIN \
    --plans "map:prepare_mem=dense,compute_rel+retrieval=df,apply_mem=dense" \
    --sweep $TOK --out $OUT/engram_deepseek.mi210_u55c.json || true

# 5. MoE (kernel configuration, 8 resident experts routed to): GPU vs U55C.
P=resident=8,route_to_resident=1
TOK=tokens=1,16,128
$PY tools/profile_pipeline.py --pipeline moe --param $P --devices dense=hip --plans dense \
    --sweep $TOK --out $OUT/moe.mi210_u55c.json || true
$PY tools/profile_pipeline.py --pipeline moe --param $P,indexer=fpga \
    --devices dense=hip,df=tapa,bitstream=$MOE_XCLBIN \
    --plans "map:prepare_mem=dense,compute_rel+retrieval+apply_mem=df" \
    --sweep $TOK --out $OUT/moe.mi210_u55c.json || true
date
git -C "$ROOT" worktree remove --force "$WT"
