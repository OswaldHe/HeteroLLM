#!/bin/bash
# Board-free hardware flow of a HeteroLLM FPGA kernel: TAPA HLS -> .xo, fast RTL
# cosim of the .xo against the framework's functional definition (tests/hw),
# then v++ link -> .xclbin. Submit from the repo root:
#   sbatch --export=ALL,KERNEL=bm25-pre      toolchain/tools/fpga_flow.sbatch
# Large kernels need more memory for synthesis (Engram: --mem=96G); LINK_ONLY=1 skips HLS and the tests;
# SKIP_COSIM=1 skips the RTL test (run it separately: tools/csim_test.sbatch with BITSTREAM_ENV/BITSTREAM).
#   sbatch --export=ALL,KERNEL=lserve-bound  toolchain/tools/fpga_flow.sbatch
#   sbatch --export=ALL,KERNEL=seer-thr     toolchain/tools/fpga_flow.sbatch
# Only c01, c02 and c05 have /opt/xilinx/platforms (tapa looks up the platform there) and XRT.
#SBATCH -J fpga-flow
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 2-00:00:00
#SBATCH --exclude=c00,c03,c04
#SBATCH -o toolchain/build/fpga_flow/%x.%j.out
set -eo pipefail
ROOT=$(pwd)
source "$ROOT/toolchain/tools/xilinx_env.sh"  # XILINX_HLS_VERSION / XILINX_VERSION (HLS / link)
export PLATFORM_REPO_PATHS=/opt/xilinx/platforms:/mnt/nas0/software/Xilinx/platforms
set -x
date
case "$KERNEL" in
  bm25-pre)     XO=bm25/bm25_pre_top.xo;        ENV=HETEROLLM_BM25_BITSTREAM;   TC="hw: U55C BM25*" ;;
  lserve-bound) XO=lserve/lserve_bound_top.xo;  ENV=HETEROLLM_LSERVE_BITSTREAM; TC="hw: the U55C LServe page*" ;;
  seer-thr) XO=seerattention/seer_threshold_top.xo; ENV=HETEROLLM_SEER_THRESHOLD_BITSTREAM; TC="hw: the U55C SeerAttention*" ;;
  dsa-hl)   XO=dsa_indexer/dsa_hl.xo;         ENV=HETEROLLM_DSA_HL_BITSTREAM; TC="hw: the U55C 64-head*" ;;
  seer-topk-hl)      XO=seerattention/seer_topk_hl.xo;      ENV=HETEROLLM_SEER_TOPK_HL_BITSTREAM;      TC="hw: U55C SeerAttention HeteroLLM*" ;;
  seer-threshold-hl) XO=seerattention/seer_threshold_hl.xo; ENV=HETEROLLM_SEER_THRESHOLD_HL_BITSTREAM; TC="hw: U55C SeerAttention HeteroLLM*" ;;
  hmt)      XO=hmt/hmt.xo;                    ENV=HETEROLLM_HMT_BITSTREAM;    TC="hw: the U55C HMT*" ;;
  engram)   XO=deepseek_engram/engram.xo;     ENV=HETEROLLM_ENGRAM_BITSTREAM; TC="hw: the U55C DeepSeek Engram*" ;;
  dsa-hl8)  XO=dsa_indexer/dsa_hl8.xo;        ENV=HETEROLLM_DSA_HL8_BITSTREAM; TC="hw: the U55C int8 indexer*" ;;
  lserve8)  XO=lserve/lserve_bound8.xo;       ENV=HETEROLLM_LSERVE8_BITSTREAM; TC="hw: the U55C LServe int8*" ;;
  *) echo "unknown KERNEL=$KERNEL"; exit 1 ;;
esac
if [ -z "$LINK_ONLY" ]; then  # LINK_ONLY=1: the .xo is built and tested; only v++ link
cd "$ROOT/kernels" && make -B hls-u55c-$KERNEL  # regenerate with this HLS release
date
# The cosim test is built from a snapshot of HEAD (a detached worktree in node-local
# scratch), so edits in the working tree while the job runs cannot break it.
WT=$(mkdir -p /scratch/$USER 2>/dev/null && echo /scratch/$USER || echo /tmp)/hlflow.$SLURM_JOB_ID
git -C "$ROOT" worktree add --detach "$WT" HEAD
cd "$WT/toolchain" && make -j8 TAPA=1 build-tapa/heterollm_tests
[ -n "$SKIP_COSIM" ] || env $ENV="$ROOT/kernels/$XO" ./build-tapa/heterollm_tests -tc="$TC" || echo "COSIM FAILED"
git -C "$ROOT" worktree remove --force "$WT"
fi
date
cd "$ROOT/kernels" && xilinx_tools impl && make xclbin-u55c-$KERNEL XSUF=$XSUF
date
ls -la "$ROOT/kernels/${XO%.xo}."*
