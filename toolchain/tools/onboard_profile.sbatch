#!/bin/bash
# On-board validation and profiling on an MI210 + U55C node (queued until both are free):
# hardware tests against the real bitstreams, then GPU vs FPGA profiles for the explorer.
#   sbatch toolchain/tools/onboard_profile.sbatch        (from the repo root)
#SBATCH -J hl-onboard
#SBATCH -p xrtb
#SBATCH --gpus=mi210:1,u55c:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 1-00:00:00
#SBATCH -o toolchain/build/onboard/%x.%j.out
set -o pipefail
ROOT=$(pwd)
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
export PATH=$HOME/miniconda3/envs/ipsearch/bin:$PATH
PY=python
DSA_XCLBIN=$ROOT/kernels/dsa_indexer/indexer_kernel.xclbin
BM25_MANUAL_XCLBIN=$ROOT/kernels/bm25/indexer_bm25.xclbin
BM25_PRE_XCLBIN=$ROOT/kernels/bm25/bm25_pre_top.xclbin
OUT=$ROOT/toolchain/python/heterollm/profiles/measured
set -x
hostname; date
/opt/public/util/xrt_device_info 2>/dev/null || xbutil examine 2>/dev/null | head -30
rocm-smi --showproductname | grep -i series
cd "$ROOT/toolchain"
make -j16 HIP=1 TAPA=1 build-hip-tapa/heterollm_tests PYTHON=$PY
make -j16 HIP=1 TAPA=1 python PYTHON=$PY

# 1. Native kernels on the board vs functional definitions.
export HETEROLLM_BITSTREAM=$DSA_XCLBIN HETEROLLM_BM25_MANUAL_BITSTREAM=$BM25_MANUAL_XCLBIN
[ -f "$BM25_PRE_XCLBIN" ] && export HETEROLLM_BM25_BITSTREAM=$BM25_PRE_XCLBIN
./build-hip-tapa/heterollm_tests -tc="hw:*"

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
date
