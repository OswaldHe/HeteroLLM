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
  dsa-hl8-2ch) XO=dsa_indexer/dsa_hl8_2ch.xo; ENV=HETEROLLM_DSA_HL8_BITSTREAM; TC="hw: the U55C int8 indexer*" ;;  # host: -DD8_KCH_N=2
  dsa-hl8-ring) XO=dsa_indexer/dsa_hl8_ring.xo; ENV=HETEROLLM_DSA_HL8_BITSTREAM; TC="hw: the U55C int8 indexer*" ;;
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
if [ -n "$TIMING" ]; then
  # TIMING=1: our own floorplan and reset pipelining instead of RapidStream (tools/xo_floorplan.py):
  # the .xo's per-instance reset chains, soft pblocks from <kernel>_floorplan.json before
  # placement, a ${FREQ:-300} MHz target, Explore placement/routing, aggressive physical
  # optimization after placement and after routing.
  cd "$ROOT/kernels" && xilinx_tools impl
  BASE=${XO%.xo}; T=$ROOT/kernels/${BASE}_timing${XSUF:-.timing}; mkdir -p "$T"  # per output: builds do not share a work directory
  PROPS=""; SPEC=$ROOT/kernels/${BASE}_floorplan.json
  [ -n "$NO_FLOORPLAN" ] && SPEC=/nonexistent  # NO_FLOORPLAN=1: reset and argument pipelines only, placer unconstrained
  if [ -f "$SPEC" ] && [ -z "$NO_RELAY" ]; then  # relays on the streams between pblocks, then resets
    python3 "$ROOT/toolchain/tools/xo_floorplan.py" relay "$ROOT/kernels/$XO" "$T/relay.xo" "$SPEC"
    python3 "$ROOT/toolchain/tools/xo_floorplan.py" reset "$T/relay.xo" "$T/kernel.xo" ${RST_STAGES:-3}
  else
    python3 "$ROOT/toolchain/tools/xo_floorplan.py" reset "$ROOT/kernels/$XO" "$T/kernel.xo" ${RST_STAGES:-3}
  fi
  if [ -f "$SPEC" ]; then
    python3 "$ROOT/toolchain/tools/xo_floorplan.py" tcl "$SPEC" "$T/floorplan.tcl" "$T/relay.xo.relays.json"
    PROPS="--vivado.prop run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=$T/floorplan.tcl"
  fi
  if [ "${FREQ:-300}" != 300 ]; then
    # For any kernel frequency but the platform's 300 MHz, vpl writes _user_impl_clk.xdc with
    # -multiply_by 1 -divide_by 1 from the MMCM's 100 MHz input: the kernel clock was timed at 100 MHz
    # (a 250 MHz request closed at ~107 MHz). Restate it at FREQ before opt_design.
    M=level0_i/ulp/ulp_ucs/inst/aclk_kernel_00_hierarchy/clkwiz_aclk_kernel_00/inst/CLK_CORE_DRP_I/clk_inst/mmcme4_adv_inst
    cat > "$T/kernel_clock.tcl" <<KCLK
create_generated_clock -name clk_kernel_00_unbuffered_net -multiply_by ${FREQ} -divide_by 100 -source [get_pins $M/CLKIN1] [get_pins $M/CLKOUT0]
puts "kernel_clock.tcl: clk_kernel_00 period [get_property PERIOD [get_clocks clk_kernel_00_unbuffered_net]] ns"
KCLK
    PROPS="$PROPS --vivado.prop run.impl_1.STEPS.OPT_DESIGN.TCL.PRE=$T/kernel_clock.tcl"
  fi
  # connectivity only from the kernel's link config (its strategy line would override the directives)
  awk '/^\[vivado\]/{skip=1} /^\[connectivity\]/{skip=0} !skip && !/^kernel_frequency/' "$ROOT/kernels/${BASE}_link.cfg" > "$T/link.cfg"
  v++ --link --target hw --platform xilinx_u55c_gen3x16_xdma_3_202210_1 --config "$T/link.cfg" \
    --temp_dir "$T/_x" --log_dir "$T/_x/logs" --report_dir "$T/_x/reports" --kernel_frequency ${FREQ:-300} $PROPS \
    --vivado.prop run.impl_1.STEPS.OPT_DESIGN.ARGS.DIRECTIVE=Explore \
    --vivado.prop run.impl_1.STEPS.PLACE_DESIGN.ARGS.DIRECTIVE=${PLACE_DIRECTIVE:-Explore} \
    --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=1 \
    --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE=AggressiveExplore \
    --vivado.prop run.impl_1.STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE=Explore \
    --vivado.prop run.impl_1.STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED=1 \
    --vivado.prop run.impl_1.STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE=AggressiveExplore \
    -o "$ROOT/kernels/${BASE}${XSUF:-.timing}.xclbin" "$T/kernel.xo"
else
cd "$ROOT/kernels" && xilinx_tools impl && make xclbin-u55c-$KERNEL XSUF=$XSUF
fi
date
ls -la "$ROOT/kernels/${XO%.xo}."*
