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
source "$ROOT/toolchain/tools/xilinx_env.sh"  # XILINX_HLS_VERSION / XILINX_VERSION (HLS / implementation)
export PLATFORM_REPO_PATHS=/opt/xilinx/platforms:/mnt/nas0/software/Xilinx/platforms
case "$KERNEL" in
  engram) XO=deepseek_engram/engram.xo; CFG=deepseek_engram/engram_link.cfg; OUT=deepseek_engram/engram.xclbin ;;
  dsa-hl) XO=dsa_indexer/dsa_hl.xo;     CFG=dsa_indexer/dsa_hl_link.cfg;     OUT=dsa_indexer/dsa_hl.xclbin ;;
  dsa-hl8) XO=dsa_indexer/dsa_hl8.xo;   CFG=dsa_indexer/dsa_hl8_link.cfg;    OUT=dsa_indexer/dsa_hl8.xclbin ;;
  dsa-hl8-ring) XO=dsa_indexer/dsa_hl8_ring.xo; CFG=dsa_indexer/dsa_hl8_ring_link.cfg; OUT=dsa_indexer/dsa_hl8_ring.xclbin ;;
  dsa-hl8-2ch)  XO=dsa_indexer/dsa_hl8_2ch.xo;  CFG=dsa_indexer/dsa_hl8_2ch_link.cfg;  OUT=dsa_indexer/dsa_hl8_2ch.xclbin ;;  # host: -DD8_KCH_N=2
  hmt)    XO=hmt/hmt.xo;                CFG=hmt/hmt_link.cfg;                OUT=hmt/hmt.xclbin ;;
  seer-topk-hl) XO=seerattention/seer_topk_hl.xo; CFG=seerattention/seer_topk_hl_link.cfg; OUT=seerattention/seer_topk_hl.xclbin ;;
  seer-threshold-hl) XO=seerattention/seer_threshold_hl.xo; CFG=seerattention/seer_threshold_hl_link.cfg; OUT=seerattention/seer_threshold_hl.xclbin ;;
  lserve) XO=lserve/lserve_bound_top.xo; CFG=lserve/lserve_bound_link.cfg;  OUT=lserve/lserve_bound_top.xclbin ;;
  lserve8) XO=lserve/lserve_bound8.xo;  CFG=lserve/lserve_bound8_link.cfg;  OUT=lserve/lserve_bound8.xclbin ;;
  bm25)   XO=bm25/bm25_pre_top.xo;      CFG=bm25/bm25_pre_link.cfg;          OUT=bm25/bm25_pre_top.xclbin ;;
  moe)    XO=moe/moe.xo;                CFG=moe/moe_link.cfg;                OUT=moe/moe.xclbin ;;
  moe-router) XO=moe/moe_router.xo;     CFG=moe/moe_router_link.cfg;         OUT=moe/moe_router.xclbin ;;
  moe-gffn)   XO=moe/moe_gffn.xo;       CFG=moe/moe_gffn_link.cfg;           OUT=moe/moe_gffn.xclbin ;;
  # manual-deployment kernels (.xo: make hls-xo-<name>), as originally linked
  dsa-manual)    XO=dsa_indexer/dsa.xo;         CFG=dsa_indexer/indexer_link.cfg;            OUT=dsa_indexer/indexer_kernel.xclbin ;;
  seer-topk-manual) XO=seerattention/seer-topk.xo; CFG=seerattention/seer_token_budget_link.cfg; OUT=seerattention/indexer_seer_token_budget.xclbin ;;
  lserve-long)   XO=lserve/lserve-long.xo;      CFG=lserve/lserve_long_link.cfg;             OUT=lserve/indexer_lserve_long_v2.xclbin ;;
  bm25-manual)   XO=bm25/bm25-manual.xo;        CFG=bm25/bm25_manual_link.cfg;               OUT=bm25/indexer_bm25.xclbin ;;
  *) echo "unknown KERNEL=$KERNEL"; exit 1 ;;
esac
# RS_JOBS: tapaopt's parallel jobs (default 8; each area synthesis is a Vivado). PLACE_DIRECTIVE: Vivado
# placement directive (default Explore; e.g. AltSpreadLogic_high for a congested design).
# OUT_SUFFIX: name the bitstream next to the current one (e.g. .rsfix), not over it.
[ -n "$OUT_SUFFIX" ] && OUT=${OUT%.xclbin}$OUT_SUFFIX.xclbin
# HLS=1: regenerate the .xo first, even if it is newer than its sources (e.g. another HLS release).
[ -n "$HLS" ] && (cd "$ROOT/kernels" && make -B hls-u55c-$KERNEL)
xilinx_tools impl
R=$ROOT/kernels/rapidstream
if [ -n "$RELINK" ]; then  # RELINK=<work dir of an earlier run>: patch its .xo and link it again
  W=$RELINK
else
W=$R/work.$KERNEL.${SLURM_JOB_ID:-0}  # per job: runs of one kernel do not collide
rm -rf "$W" && mkdir -p "$W"
awk '/^\[vivado\]/{skip=1} /^\[connectivity\]/{skip=0} !skip && !/^nk=/ && !/^kernel_frequency/' "$ROOT/kernels/$CFG" > "$W/link.ini"
cp "$ROOT/kernels/$XO" "$W/kernel.xo"
# READONLY_MMAP=1: turn off the async_mmap channels a task never uses (tools/xo_readonly_mmap.py),
# so their FIFOs are not floorplanned dies away from the adapter. Off by default: it did not make
# Engram, LServe-long or the manual BM25 kernel routable (BM25 routed without it, not with it).
[ -z "$READONLY_MMAP" ] || python3 "$ROOT/toolchain/tools/xo_readonly_mmap.py" "$W/kernel.xo"
FP=${FLOORPLAN:-$R/floorplan_$KERNEL.json}  # per-kernel cell pre-assignments (FLOORPLAN=<file> overrides)
[ -f "$FP" ] || FP=$R/floorplan_config.json
cd "$W"
set -x
date
rapidstream-tapaopt -j ${RS_JOBS:-8} --work-dir "$W/build" --tapa-xo-path "$W/kernel.xo" \
  --device-config "$R/u55c_device.json" --floorplan-config "$FP" \
  --pipeline-config "$R/pipeline_config.json" --implementation-config "$R/impl_config.json" \
  --connectivity-ini "$W/link.ini"
fi
date
# RapidStream's global FSM leaves global_fsm_ap_done undriven: every task stays "done" after the
# first run and later runs return at once without running (tools/rs_fix_global_fsm.py). Patch
# each solution's .xo, then implement it (run_vitis.sh, which --run-impl would have run unpatched).
# GEN_ONLY=1: generate and patch the floorplans, implement none (then one job per solution:
# RELINK=<work dir> SOLUTION=<n>, which also names the bitstream .sol<n>).
[ -n "$SOLUTION" ] && OUT=${OUT%.xclbin}.sol$SOLUTION.xclbin
for S in "$W"/build/dse/solution_*; do
  [ -f "$S/updated.xo" ] || continue
  [ -n "$SOLUTION" ] && [ "$S" != "$W/build/dse/solution_$SOLUTION" ] && continue
  python3 "$ROOT/toolchain/tools/rs_fix_global_fsm.py" "$S/updated.xo"
  if [ ! -f "$S/run_vitis.sh" ]; then  # tapaopt writes it only with --run-impl: the same v++ link
    # (awk reads to the end: with pipefail, closing the pipe early would end the script)
    TOP=$(unzip -l "$S/updated.xo" | awk '!t && match($0, /tapa_xrtl_[A-Za-z0-9_]+_1_0\//) { t = substr($0, RSTART + 10, RLENGTH - 15) } END { print t }')
    cat > "$S/run_vitis.sh" <<RUNV
TOP=$TOP
PLATFORM=xilinx_u55c_gen3x16_xdma_3_202210_1
OUTPUT_DIR="\$(pwd)/vitis_run_hw"
v++ --link --kernel \${TOP} --platform \${PLATFORM} --target hw --report_level 2 \\
  --temp_dir "\${OUTPUT_DIR}/\${TOP}_\${PLATFORM}.temp" --optimize 3 --connectivity.nk \${TOP}:1:\${TOP} --save-temps \\
  "$S/updated.xo" --vivado.synth.jobs 8 --vivado.prop=run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=1 \\
  --vivado.prop=run.impl_1.STEPS.OPT_DESIGN.ARGS.DIRECTIVE=Explore \\
  --vivado.prop=run.impl_1.STEPS.PLACE_DESIGN.ARGS.DIRECTIVE=${PLACE_DIRECTIVE:-Explore} \\
  --vivado.prop=run.impl_1.STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE=Explore \\
  --vivado.prop=run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=$S/xdc/floorplan.xdc \\
  --config "$W/link.ini" --remote_ip_cache /var/tmp/\$USER/remote_ip_cache \\
  --output "\${OUTPUT_DIR}/\${TOP}_\${PLATFORM}.xclbin" --kernel_frequency 300
RUNV
  fi
  [ -n "$GEN_ONLY" ] && { echo "GENERATED: $S ($(python3 -c "import json; d=json.load(open('$S/floorplan.json')); print(len(set(d.values())), 'slots used')" 2>/dev/null))"; continue; }
  rm -rf "$S/vitis_run_hw"
  (cd "$S" && bash run_vitis.sh) || echo "IMPLEMENTATION FAILED: $S"
done
[ -n "$GEN_ONLY" ] && exit 0
# The bitstream of the solution linked here (with SOLUTION) or the newest one.
[ -n "$SOLUTION" ] && W_X="$W/build/dse/solution_$SOLUTION" || W_X="$W/build"
date
X=$(find "$W_X" -name "*.xclbin" -printf "%T@ %p\n" | sort -n | tail -1 | cut -d' ' -f2)
if [ -n "$X" ]; then
  [ -f "$ROOT/kernels/$OUT" ] && cp -p "$ROOT/kernels/$OUT" "$ROOT/kernels/${OUT%.xclbin}.prev.xclbin"  # the previous build
  cp "$X" "$ROOT/kernels/$OUT" && echo "XCLBIN: $X -> kernels/$OUT ($(xclbinutil --info --input "$X" 2>/dev/null | grep -A3 'Name: *DATA_CLK' | grep -oE '[0-9]+ MHz'))"
else
  echo "NO XCLBIN"
fi
