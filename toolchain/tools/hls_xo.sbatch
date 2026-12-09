#!/bin/bash
# HLS of kernels to .xo (no board needed), for RTL co-simulation profiling of
# the DF wrappers. Submit from the repo root:
#   sbatch --export=ALL,XO="dsa seer-topk" toolchain/tools/hls_xo.sbatch
# (names: kernels/Makefile hls-xo-<name>).
#SBATCH -J hl-hls
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 1-00:00:00
#SBATCH --exclude=c00,c03,c04
#SBATCH -o toolchain/build/fpga_flow/%x.%j.out
set -eo pipefail
ROOT=$(pwd)
source /etc/profile.d/lmod.sh 2>/dev/null || true
module unload gurobi 2>/dev/null || true
unset GRB_LICENSE_FILE GUROBI_HOME
module load xilinx/vivado/2023.2 2>/dev/null || true
export PATH=$HOME/.rapidstream-tapa/usr/bin:/mnt/software/xilinx/Vitis/2023.2/bin:$PATH
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1 || true
set -x
for K in $XO; do
  date
  (cd "$ROOT/kernels" && make hls-xo-$K) || echo "HLS FAILED: $K"
done
date
