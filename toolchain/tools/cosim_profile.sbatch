#!/bin/bash
# FPGA latency estimates without a board: each DF wrapper is profiled against
# its kernel's .xo in RTL co-simulation; the stage time is the simulated kernel
# time plus the launch overhead plus the wrapper's host work (heterollm::SimClock).
# Sizes: the report's where xsim allows; the explorer interpolates along the size axis.
# Simulated time is scaled from the testbench's 250 MHz to the clock the kernel's .xclbin closed at.
# One RTL simulation per distinct kernel call (timed_invoke caches the simulated time), so the
# stage time is a warm median over 11 repeats (host work on shared nodes is noisy). Float operators simulate as cycle-exact behavioral models (tools/sim_float_models.py) instead of
# the Floating-Point IP's gate-level netlist; FLOAT_IP=1 keeps the IP.
# Output: python/heterollm/profiles/measured/<workload>.u55c_cosim.json. Submit from the repo root:
#   sbatch --export=ALL,WORKLOADS="dsa seer_topk" toolchain/tools/cosim_profile.sbatch
# Engram holds its 1.3 GB tables three times during simulation: give it --mem=64G.
#SBATCH -J hl-cosim
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 2-00:00:00
#SBATCH --exclude=c00,c03,c04
#SBATCH -o toolchain/build/cosim/%x.%j.out
set -o pipefail
ROOT=$(pwd)
source "$ROOT/toolchain/tools/xilinx_env.sh"  # XILINX_HLS_VERSION (default 2024.2)
PY=$HOME/miniconda3/bin/python
OUT=$ROOT/toolchain/python/heterollm/profiles/measured
K=$ROOT/kernels
WT=$(mkdir -p /scratch/$USER 2>/dev/null && echo /scratch/$USER || echo /tmp)/hlcosim.$SLURM_JOB_ID
git -C "$ROOT" worktree add --detach "$WT" HEAD
cd "$WT/toolchain" && make -j8 TAPA=1 python PYTHON=$PY >/dev/null || { echo "BUILD FAILED"; exit 1; }
FUSED="map:prepare_mem=host,compute_rel+retrieval=df,apply_mem=host"
run() {  # workload, pipeline, xo, params, sweep, [plan], [extra args]
  local xo=$K/$3 plan=${6:-$FUSED}
  [ -n "$SWEEP" ] && set -- "$1" "$2" "$3" "$4" "$SWEEP" "${@:6}"  # SWEEP=seq_len=4096 overrides the sizes
  [ -f "$xo" ] || { echo "SKIP $1: no $xo"; return; }
  echo "=== $1 ($(date))"
  # Simulated cycles at the clock the bitstream closed at (the testbench runs at 250 MHz)
  local xclbin=${xo%.xo}.xclbin mhz=""
  [ -f "$xclbin" ] && mhz=$(xclbinutil --info --input "$xclbin" 2>/dev/null | grep -A3 'Name: *DATA_CLK' | grep -oE '[0-9]+ MHz' | grep -oE '[0-9]+')
  echo "kernel clock: ${mhz:-250 (no bitstream)} MHz"
  export HETEROLLM_COSIM_KERNEL_MHZ=$mhz
  if [ -z "$FLOAT_IP" ]; then
    $PY tools/sim_float_models.py "$xo" "$WT/$1.sim.xo" && xo=$WT/$1.sim.xo
  fi
  $PY tools/profile_pipeline.py --pipeline "$2" --param "$4" --devices "dense=emulated,df=tapa,bitstream=$xo" \
      --plans "$plan" --sweep "$5" --repeat 11 --warmup 1 --warmup-seconds 0 --memory-repeat 1 --out "${OUTFILE:-$OUT/$1.u55c_cosim.json}" "${@:7}" || echo "FAILED: $1"
}
for W in $WORKLOADS; do
  case $W in
    dsa)            run dsa dsa dsa_indexer/dsa_hl.xo d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048,indexer=fpga seq_len=8192,32768,131072,524288 "" --env batch=1 ;;
    dsa_int8)       run dsa_int8 dsa dsa_indexer/dsa_hl8.xo d_latent=512,d_index=128,index_heads=64,heads=16,top_k=2048,precision=int8,indexer=fpga seq_len=8192,16384 "" --env batch=1 ;;
    lserve_int8)    run lserve_int8 lserve lserve/lserve_bound8.xo head_dim=128,page_size=16,top_k=64,precision=int8,indexer=fpga seq_len=16384,65536,262144 ;;
    lserve)         run lserve lserve lserve/lserve_bound_top.xo head_dim=128,page_size=16,top_k=64,indexer=fpga seq_len=16384,65536,262144,1048576 ;;
    lserve_maxdot)  run lserve_maxdot lserve lserve/lserve-long.xo head_dim=128,top_k=64,variant=maxdot,indexer=fpga seq_len=4096,8192,16384 ;;
    seer_topk)      run seer_topk seer_topk seerattention/seer_topk_hl.xo head_dim=128,d_gate=128,block_size=64,top_k=32,variant=int,indexer=fpga seq_len=16384,65536,262144 ;;
    seer_topk_manual) run seer_topk_manual seer_topk seerattention/seer-topk.xo head_dim=128,d_gate=128,block_size=64,top_k=32,variant=int,fpga_kernel=manual,indexer=fpga seq_len=16384,65536,262144 ;;
    seer_threshold) run seer_threshold seer_threshold seerattention/seer_threshold_hl.xo head_dim=128,d_gate=128,block_size=64,variant=int,int_threshold=2000,indexer=fpga seq_len=16384,65536,262144 ;;
    seer_threshold_manual) run seer_threshold_manual seer_threshold seerattention/seer_threshold_top.xo head_dim=128,d_gate=128,block_size=64,variant=int,int_threshold=2000,fpga_kernel=manual,indexer=fpga seq_len=16384,65536,262144 ;;
    bm25_rag)       run bm25_rag bm25_rag bm25/bm25_pre_top.xo top_k=16,indexer=fpga num_docs=100000,400000,1000000 ;;
    bm25_manual)    run bm25_manual bm25_rag bm25/bm25-manual.xo top_k=16,variant=manual,indexer=fpga num_docs=2000,4000,8000 ;;
    hmt)            run hmt hmt hmt/hmt.xo d_model=4096,d_key=128,segment_len=512,indexer=fpga num_memories=1024,8192,65536 ;;
    engram)         run engram engram deepseek_engram/engram.xo variant=deepseek,indexer=fpga tokens=4,8 ;;
    moe)            run moe moe moe/moe_router.xo resident=32,indexer=fpga_router tokens=1,16,128 ;;  # router + top-k on DF
    moe_ffn)        run moe_ffn moe moe/moe.xo resident=4,route_to_resident=1,indexer=fpga tokens=1,2 "map:prepare_mem=host,compute_rel+retrieval+apply_mem=df" ;;
    *) echo "unknown workload $W" ;;
  esac
done
git -C "$ROOT" worktree remove --force "$WT"
date
