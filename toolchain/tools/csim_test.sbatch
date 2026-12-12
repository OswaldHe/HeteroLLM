#!/bin/bash
# Long TAPA software-simulation tests (e.g. the MoE kernel at its full size)
# from a snapshot of HEAD. Submit from the repo root:
#   sbatch --export=ALL,TC="hw: the U55C MoE*" toolchain/tools/csim_test.sbatch
#SBATCH -J hl-csim
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 1-00:00:00
#SBATCH --exclude=c00,c03,c04
#SBATCH -o toolchain/build/csim/%x.%j.out
set -eo pipefail
ROOT=$(pwd)
source "$ROOT/toolchain/tools/xilinx_env.sh"  # XILINX_HLS_VERSION (default 2024.2)
WT=$(mkdir -p /scratch/$USER 2>/dev/null && echo /scratch/$USER || echo /tmp)/hlcsim.$SLURM_JOB_ID
git -C "$ROOT" worktree add --detach "$WT" HEAD
# HOST_DEFS: preprocessor definitions for the host build (e.g. -DD8_KCH_N=2 for a two-channel DSA .xo)
cd "$WT/toolchain" && make -j${JOBS:-16} TAPA=1 ${HOST_DEFS:+CXXFLAGS="-std=c++17 -O2 -g -Wall -Wextra -fPIC $HOST_DEFS"} build-tapa/heterollm_tests
date
# Optional RTL cosim: BITSTREAM_ENV=HETEROLLM_HMT_BITSTREAM BITSTREAM=$ROOT/kernels/hmt/hmt.xo
# (float operators as behavioral models, tools/sim_float_models.py; FLOAT_IP=1 keeps the IP)
if [ -n "$BITSTREAM_ENV" ] && [ -z "$FLOAT_IP" ] && [ "${BITSTREAM%.xo}" != "$BITSTREAM" ]; then
  python3 "$WT/toolchain/tools/sim_float_models.py" "$BITSTREAM" "$WT/sim.xo" && BITSTREAM=$WT/sim.xo
fi
[ -n "$BITSTREAM_ENV" ] && export "$BITSTREAM_ENV=$BITSTREAM"
/usr/bin/time -v ./build-tapa/heterollm_tests -tc="$TC" --duration=true 2>&1 | grep -v "^\s*$"
date
git -C "$ROOT" worktree remove --force "$WT"
