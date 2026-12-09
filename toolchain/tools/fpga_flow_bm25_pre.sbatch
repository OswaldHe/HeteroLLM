#!/bin/bash
# Board-free hardware flow of the precomputed-TF-IDF BM25 kernel:
# TAPA HLS -> .xo, fast RTL cosim of the .xo against the framework's functional
# definition (tests/hw), then v++ link -> .xclbin. Submit from the repo root:
#   sbatch toolchain/tools/fpga_flow_bm25_pre.sbatch
#SBATCH -J bm25-pre-flow
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 2-00:00:00
#SBATCH -o toolchain/build/fpga_flow/%x.%j.out
set -eo pipefail
ROOT=$(pwd)
source /etc/profile.d/lmod.sh 2>/dev/null || true
module load xilinx/vivado/2023.2 2>/dev/null || true
export PATH=$HOME/.rapidstream-tapa/usr/bin:/mnt/software/xilinx/Vitis/2023.2/bin:$PATH
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1 || true
export PLATFORM_REPO_PATHS=/opt/xilinx/platforms:/mnt/nas0/software/Xilinx/platforms
set -x
date
cd "$ROOT/kernels" && make hls-u55c-bm25-pre
date
cd "$ROOT/toolchain" && make -j8 TAPA=1 build-tapa/heterollm_tests
HETEROLLM_BM25_BITSTREAM="$ROOT/kernels/bm25/bm25_pre_top.xo" ./build-tapa/heterollm_tests -tc="hw: U55C BM25*" || echo "COSIM FAILED"
date
cd "$ROOT/kernels" && make xclbin-u55c-bm25-pre
date
ls -la "$ROOT/kernels/bm25/bm25_pre_top."*
