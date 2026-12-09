#!/bin/bash
# GPU baseline profiles (tools/gpu_profile.sh) on one MI210, built from HEAD.
# Submit from the repo root, optionally for a subset:
#   sbatch --export=ALL,ONLY="seer_topk_int seer_threshold_int" toolchain/tools/gpu_profile.sbatch
# ONLY=idle measures the settled idle power only.
#SBATCH -J hl-gpu
#SBATCH -p batch
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --gpus=mi210:1
#SBATCH -t 12:00:00
#SBATCH -o toolchain/build/gpu/%x.%j.out
set -o pipefail
ROOT=$(pwd)
PY=$HOME/miniconda3/bin/python
WT=$(mkdir -p /scratch/$USER 2>/dev/null && echo /scratch/$USER || echo /tmp)/hlgpu.$SLURM_JOB_ID
git -C "$ROOT" worktree add --detach "$WT" HEAD
cd "$WT/toolchain" && make -j4 HIP=1 python PYTHON=$PY >/dev/null || { echo "BUILD FAILED"; exit 1; }
# Settled idle power of the GPU (energy model), then the profiles.
$PY tools/measure_idle.py --devices dense=hip --out $ROOT/toolchain/python/heterollm/profiles/measured/idle.mi210.json \
    || echo "FAILED: idle power"
[ "$ONLY" = "idle" ] || OUT=$ROOT/toolchain/python/heterollm/profiles/measured PY=$PY bash tools/gpu_profile.sh
git -C "$ROOT" worktree remove --force "$WT"
