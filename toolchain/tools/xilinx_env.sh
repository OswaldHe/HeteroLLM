# Xilinx tool environment shared by the FPGA flows (source it). Two releases:
#   XILINX_HLS_VERSION  HLS through TAPA, and xsim co-simulation of its RTL (default 2024.2:
#                       the newest release with vitis_hls, which TAPA drives; 2025.1 and
#                       later have no vitis_hls and TAPA rejects them)
#   XILINX_VERSION      v++ link and Vivado implementation, RapidStream included (default
#                       2026.1, the newest release; it implements 2024.2 HLS output for the
#                       U55C platform: the Seer threshold kernel closes at 300 MHz, 293 with 2023.2)
# Each is the cluster module xilinx/vivado/<release>. `xilinx_tools hls` and `xilinx_tools impl`
# switch between them; sourcing this file selects the HLS release. HLS_INCLUDE is its headers.
XILINX_HLS_VERSION=${XILINX_HLS_VERSION:-2024.2}
XILINX_VERSION=${XILINX_VERSION:-2026.1}
source /etc/profile.d/lmod.sh 2>/dev/null || true
# A loaded gurobi module (GRB_LICENSE_FILE) makes Vivado's placer fail to open its license.
module unload gurobi 2>/dev/null || true
unset GRB_LICENSE_FILE GUROBI_HOME

xilinx_tools() {  # hls | impl
  local v=$XILINX_HLS_VERSION
  [ "$1" = impl ] && v=$XILINX_VERSION
  [ -d "$PWD" ] || cd "$HOME"  # Lmod fails in a removed working directory (e.g. a deleted worktree)
  module unload xilinx/vivado 2>/dev/null || true
  # Drop every Xilinx tool directory already on PATH (e.g. a release the login shell put
  # there outside the module system), so one release runs; XRT stays.
  PATH=$(printf '%s' "$PATH" | tr ':' '\n' |
         grep -vE '/xilinx/(tools/)?(Vivado|Vitis|Vitis_HLS|Model_Composer|DocNav|PDM|20[0-9][0-9]\.[0-9])(/|$)' | paste -sd:)
  unset XILINX_HLS XILINX_VITIS XILINX_VIVADO
  module load "xilinx/vivado/$v" || { echo "no module xilinx/vivado/$v" >&2; return 1; }
  export PATH=$HOME/.rapidstream:$HOME/.rapidstream-tapa/usr/bin:$PATH
  HLS_INCLUDE=
  local d
  for d in "$XILINX_HLS/include" "$XILINX_VITIS/include"; do
    [ -f "$d/ap_int.h" ] && { HLS_INCLUDE=$d; break; }
  done
  export HLS_INCLUDE
  echo "Xilinx $1 tools $v: $(command -v vitis_hls || echo 'no vitis_hls') | $(command -v v++) | $(command -v vivado)"
}
export XILINX_HLS_VERSION XILINX_VERSION
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1 || true
xilinx_tools hls
