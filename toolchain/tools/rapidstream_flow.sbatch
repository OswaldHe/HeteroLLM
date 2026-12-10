#!/bin/bash
# Floorplanned implementation of a large TAPA kernel with RapidStream (tapaopt):
# tasks are partitioned over the U55C's 2 x 3 slots and inter-slot streams are
# pipelined, then Vivado implements the result. For kernels that a plain v++ link
# cannot route (one SLR crowded). Configs: kernels/rapidstream/. Submit from the repo root:
#   sbatch --export=ALL,KERNEL=engram toolchain/tools/rapidstream_flow.sbatch
#SBATCH -J hl-rs
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 2-00:00:00
#SBATCH --exclude=c00,c03,c04
#SBATCH -o toolchain/build/fpga_flow/%x.%j.out
set -eo pipefail
ROOT=$(pwd)
source /etc/profile.d/lmod.sh 2>/dev/null || true
module unload gurobi 2>/dev/null || true
unset GRB_LICENSE_FILE GUROBI_HOME
module load xilinx/vivado/2023.2 2>/dev/null || true
export PATH=$HOME/.rapidstream:$HOME/.rapidstream-tapa/usr/bin:/mnt/software/xilinx/Vitis/2023.2/bin:$PATH
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1 || true
export PLATFORM_REPO_PATHS=/opt/xilinx/platforms:/mnt/nas0/software/Xilinx/platforms
case "$KERNEL" in
  engram) XO=deepseek_engram/engram.xo; CFG=deepseek_engram/engram_link.cfg; OUT=deepseek_engram/engram.xclbin ;;
  dsa-hl) XO=dsa_indexer/dsa_hl.xo;     CFG=dsa_indexer/dsa_hl_link.cfg;     OUT=dsa_indexer/dsa_hl.xclbin ;;
  hmt)    XO=hmt/hmt.xo;                CFG=hmt/hmt_link.cfg;                OUT=hmt/hmt.xclbin ;;
  *) echo "unknown KERNEL=$KERNEL"; exit 1 ;;
esac
# HLS=1: regenerate the .xo first (make hls-u55c-$KERNEL).
[ -n "$HLS" ] && (cd "$ROOT/kernels" && make hls-u55c-$KERNEL)
R=$ROOT/kernels/rapidstream
W=$R/work.$KERNEL.${SLURM_JOB_ID:-0}  # per job: runs of one kernel do not collide
rm -rf "$W" && mkdir -p "$W"
awk '/^\[vivado\]/{skip=1} /^\[connectivity\]/{skip=0} !skip && !/^nk=/ && !/^kernel_frequency/' "$ROOT/kernels/$CFG" > "$W/link.ini"
cp "$ROOT/kernels/$XO" "$W/kernel.xo"
FP=$R/floorplan_$KERNEL.json  # per-kernel cell pre-assignments, if any
[ -f "$FP" ] || FP=$R/floorplan_config.json
cd "$W"
set -x
date
rapidstream-tapaopt -j 8 --work-dir "$W/build" --tapa-xo-path "$W/kernel.xo" \
  --device-config "$R/u55c_device.json" --floorplan-config "$FP" \
  --pipeline-config "$R/pipeline_config.json" --run-impl --implementation-config "$R/impl_config.json" \
  --connectivity-ini "$W/link.ini"
date
X=$(find "$W/build" -name "*.xclbin" -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2)
[ -n "$X" ] && cp "$X" "$ROOT/kernels/$OUT" && echo "XCLBIN: $X -> kernels/$OUT" || echo "NO XCLBIN"
