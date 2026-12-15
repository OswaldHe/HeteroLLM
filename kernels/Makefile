TOOL=tapa
# HLS headers of the loaded release (toolchain/tools/xilinx_env.sh sets HLS_INCLUDE)
HLS_INCLUDE ?= /mnt/software/xilinx/Vitis/2024.2/include
HIP_TOOL=hipcc
ROCM_LIB=/opt/rocm/lib
TOP=indexer_top
FLAGS=-std=c++17 -Wno-attributes -Wno-unknown-pragmas -Wno-unused-label -isystem /home/oswaldhe/.rapidstream-tapa/usr/include -isystem $(HLS_INCLUDE) 
LINK_OPS=-L /home/oswaldhe/.rapidstream-tapa/usr/lib -Wl,-rpath,/home/oswaldhe/.rapidstream-tapa/usr/lib -ltapa -lcontext -lfrt -lglog -lgflags -lOpenCL -ltinyxml2 -lyaml-cpp -lthread -L$(ROCM_LIB) -lrocblas


csim: indexer_vanilla.h indexer_tb.cpp
	$(TOOL) g++ -- $^ -o indexer_vanilla

csim_lut: indexer_lut.h indexer_lut_tb.cpp
	$(TOOL) g++ -- $^ -o indexer_lut

csim_seer_threshold: indexer_seer_threshold_tb.cpp
	$(TOOL) g++ -- $< -o indexer_seer_threshold

csim_seer_token_budget: indexer_seer_token_budget_tb.cpp
	$(TOOL) g++ -- $< -o indexer_seer_token_budget

csim_lserve: indexer_lserve_tb.cpp
	$(TOOL) g++ -- $< -o indexer_lserve

csim_lserve_long: indexer_lserve_long_tb.cpp
	$(TOOL) g++ -- $< -o indexer_lserve_long

csim_bm25: indexer_bm25_tb.cpp
	$(TOOL) g++ -- $< -o indexer_bm25

hip_csim: indexer_hip.cpp
	$(HIP_TOOL) $(FLAGS) $^ $(LINK_OPS) -o indexer_vanilla_hip

hip_csim_lut: indexer_lut_hip.cpp
	$(HIP_TOOL) $(FLAGS) $^ $(LINK_OPS) -o indexer_lut_hip

simple: simplist.h indexer_tb.cpp
	$(TOOL) g++ -- $^ -o simplist

hls: indexer_vanilla.h
	$(TOOL) compile --top $(TOP) --part-num xcv80-lsva4737-2MHP-e-S --clock-period 3.33 -f $< -o $(TOP).xo

hls-u55c: indexer_vanilla.h
	$(TOOL) compile --top $(TOP) --platform xilinx_u55c_gen3x16_xdma_3_202210_1 -f $< -o $(TOP).xo

hls-u55c-lut: indexer_lut.h
	$(TOOL) compile --top $(TOP) --platform xilinx_u55c_gen3x16_xdma_3_202210_1 -f $< -o $(TOP).xo

hls-u55c-seer-threshold: indexer_seer_threshold.h
	$(TOOL) compile --top $(TOP) --platform xilinx_u55c_gen3x16_xdma_3_202210_1 -f $< -o $(TOP).xo

hls-u55c-seer-token-budget: indexer_seer_token_budget.h
	$(TOOL) compile --top $(TOP) --platform xilinx_u55c_gen3x16_xdma_3_202210_1 -f $< -o $(TOP).xo

hls-u55c-lserve: indexer_lserve.h
	$(TOOL) compile --top $(TOP) --platform xilinx_u55c_gen3x16_xdma_3_202210_1 -f $< -o $(TOP).xo

hls-u55c-lserve-long: indexer_lserve_long.h
	$(TOOL) compile --top $(TOP) --platform xilinx_u55c_gen3x16_xdma_3_202210_1 -f $< -o $(TOP).xo

# HeteroLLM precomputed-TF-IDF BM25 kernel (bm25/indexer_bm25_pre.h): HLS, then link.
PLATFORM ?= xilinx_u55c_gen3x16_xdma_3_202210_1
VPP ?= v++
hls-u55c-bm25-pre: bm25/indexer_bm25_pre.h
	$(TOOL) --work-dir bm25/work.bm25_pre compile --top bm25_pre_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o bm25/bm25_pre_top.xo

xclbin-u55c-bm25-pre: bm25/bm25_pre_top.xo bm25/bm25_pre_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config bm25/bm25_pre_link.cfg --temp_dir bm25/_x.bm25_pre \
		--log_dir bm25/_x.bm25_pre/logs --report_dir bm25/_x.bm25_pre/reports -o bm25/bm25_pre_top.xclbin $<

# HeteroLLM LServe page-bound kernel (lserve/lserve_bound.h).
hls-u55c-lserve-bound: lserve/lserve_bound.h
	$(TOOL) --work-dir lserve/work.lserve_bound compile --top lserve_bound_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o lserve/lserve_bound_top.xo

xclbin-u55c-lserve-bound: lserve/lserve_bound_top.xo lserve/lserve_bound_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config lserve/lserve_bound_link.cfg --temp_dir lserve/_x.lserve_bound \
		--log_dir lserve/_x.lserve_bound/logs --report_dir lserve/_x.lserve_bound/reports -o lserve/lserve_bound_top.xclbin $<

# SeerAttention threshold kernel (seerattention/indexer_seer_threshold.h): the prebuilt
# indexer_seer*.xclbin predate its THRESHOLD argument.
hls-u55c-seer-thr: seerattention/indexer_seer_threshold.h
	$(TOOL) --work-dir seerattention/work.seer_threshold compile --top indexer_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o seerattention/seer_threshold_top.xo

xclbin-u55c-seer-thr: seerattention/seer_threshold_top.xo seerattention/seer_threshold_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config seerattention/seer_threshold_link.cfg --temp_dir seerattention/_x.seer_threshold \
		--log_dir seerattention/_x.seer_threshold/logs --report_dir seerattention/_x.seer_threshold/reports -o seerattention/seer_threshold_top.xclbin $<

hls-u55c-bm25: indexer_bm25.h
	$(TOOL) compile --top $(TOP) --platform xilinx_u55c_gen3x16_xdma_3_202210_1 -f $< -o $(TOP).xo

clean:
	rm -f indexer_vanilla indexer_lut indexer_seer_threshold indexer_seer_token_budget indexer_lserve indexer_bm25 *.xo work.out
# Kernel objects (.xo) of the manual-deployment kernels for RTL co-simulation
# profiling of the DF wrappers (toolchain/tools/hls_xo.sbatch); one work
# directory and output per kernel: make hls-xo-<name>.
XO_SRC_dsa         := dsa_indexer/indexer_vanilla.h
XO_TOP_dsa         := indexer_top
XO_SRC_seer-topk   := seerattention/indexer_seer_token_budget.h
XO_TOP_seer-topk   := indexer_top
XO_SRC_lserve-long := lserve/indexer_lserve_long.h
XO_TOP_lserve-long := indexer_top
XO_SRC_bm25-manual := bm25/indexer_bm25.h
XO_TOP_bm25-manual := indexer_top
XO_SRC_engram      := deepseek_engram/engram.h
XO_TOP_engram      := engram_fpga_top
XO_SRC_moe         := moe/moe_kernel.cpp
XO_TOP_moe         := moe_fpga_top
XO_SRC_hmt         := hmt/hmt_recall.h
XO_TOP_hmt         := hmt_recall_top
hls-xo-%:
	$(TOOL) --work-dir $(dir $(XO_SRC_$*))work.xo_$* compile --top $(XO_TOP_$*) --platform $(PLATFORM) \
		--clock-period 3.33 -f $(XO_SRC_$*) -o $(dir $(XO_SRC_$*))$*.xo

# HeteroLLM HMT recall kernel (hmt/hmt_recall.h): link of its .xo (make hls-xo-hmt).
xclbin-u55c-hmt: hmt/hmt.xo hmt/hmt_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config hmt/hmt_link.cfg --temp_dir hmt/_x.hmt \
		--log_dir hmt/_x.hmt/logs --report_dir hmt/_x.hmt/reports -o hmt/hmt.xclbin $<

# Iteration-1 kernels as file targets (rebuilt only when the source changes) for tools/fpga_flow.sbatch.
dsa_indexer/dsa_hl.xo: dsa_indexer/indexer_hl.h
	$(TOOL) --work-dir dsa_indexer/work.dsa_hl compile --top dsa_indexer_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
hls-u55c-dsa-hl: dsa_indexer/dsa_hl.xo
xclbin-u55c-dsa-hl: dsa_indexer/dsa_hl.xo dsa_indexer/dsa_hl_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config dsa_indexer/dsa_hl_link.cfg --temp_dir dsa_indexer/_x.dsa_hl \
		--log_dir dsa_indexer/_x.dsa_hl/logs --report_dir dsa_indexer/_x.dsa_hl/reports -o dsa_indexer/dsa_hl.xclbin $<
dsa_indexer/dsa_hl8.xo: dsa_indexer/indexer_hl8.h
	$(TOOL) --work-dir dsa_indexer/work.dsa_hl8 compile --top dsa8_indexer_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
hls-u55c-dsa-hl8: dsa_indexer/dsa_hl8.xo
# Two key channels (half the MAC engines): the host must be built with -DD8_KCH_N=2 as well.
dsa_indexer/dsa_hl8_2ch.xo: dsa_indexer/indexer_hl8.h
	$(TOOL) --work-dir dsa_indexer/work.dsa_hl8_2ch compile --top dsa8_indexer_top --platform $(PLATFORM) --clock-period 3.33 \
		--cflags -DD8_KCH_N=2 -f $< -o $@
hls-u55c-dsa-hl8-2ch: dsa_indexer/dsa_hl8_2ch.xo
# Query operands in per-multiplier register rings instead of LUTRAM banks (kernel-internal).
# The installed int8 DSA bitstream (dsa_hl8.xclbin, 230 MHz): register-ring query operands and the
# compaction top-k selection (the int8 DSA hangs seen on the board were the host's buffer banks).
dsa_indexer/dsa_hl8_ring.xo: dsa_indexer/indexer_hl8.h
	$(TOOL) --work-dir dsa_indexer/work.dsa_hl8_ring compile --top dsa8_indexer_top --platform $(PLATFORM) --clock-period 3.33 \
		--cflags -DD8_QRING --cflags -DD8_TOPK_COMPACT -f $< -o $@
hls-u55c-dsa-hl8-ring: dsa_indexer/dsa_hl8_ring.xo
lserve/lserve_bound8.xo: lserve/lserve_bound8.h
	$(TOOL) --work-dir lserve/work.lserve_bound8 compile --top lserve_bound8_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
hls-u55c-lserve8: lserve/lserve_bound8.xo
# XSUF: output name suffix (e.g. .plain: a plain v++ link next to a RapidStream build)
XSUF ?=
xclbin-u55c-lserve8: lserve/lserve_bound8.xo lserve/lserve_bound8_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config lserve/lserve_bound8_link.cfg --temp_dir lserve/_x.lserve_bound8 \
		--log_dir lserve/_x.lserve_bound8/logs --report_dir lserve/_x.lserve_bound8/reports -o lserve/lserve_bound8$(XSUF).xclbin $<
xclbin-u55c-dsa-hl8: dsa_indexer/dsa_hl8.xo dsa_indexer/dsa_hl8_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config dsa_indexer/dsa_hl8_link.cfg --temp_dir dsa_indexer/_x.dsa_hl8 \
		--log_dir dsa_indexer/_x.dsa_hl8/logs --report_dir dsa_indexer/_x.dsa_hl8/reports -o dsa_indexer/dsa_hl8$(XSUF).xclbin $<

# HeteroLLM SeerAttention topk indexer (seerattention/seer_hl.h): resident keys, 16 channels.
seerattention/seer_topk_hl.xo: seerattention/seer_hl.h
	$(TOOL) --work-dir seerattention/work.seer_topk_hl compile --top seer_topk_hl_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
hls-u55c-seer-topk-hl: seerattention/seer_topk_hl.xo
xclbin-u55c-seer-topk-hl: seerattention/seer_topk_hl.xo seerattention/seer_topk_hl_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config seerattention/seer_topk_hl_link.cfg --temp_dir seerattention/_x.seer_topk_hl \
		--log_dir seerattention/_x.seer_topk_hl/logs --report_dir seerattention/_x.seer_topk_hl/reports -o seerattention/seer_topk_hl.xclbin $<

# HeteroLLM SeerAttention threshold indexer (seerattention/seer_hl.h): resident keys, 16 channels.
seerattention/seer_threshold_hl.xo: seerattention/seer_hl.h
	$(TOOL) --work-dir seerattention/work.seer_threshold_hl compile --top seer_threshold_hl_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
hls-u55c-seer-threshold-hl: seerattention/seer_threshold_hl.xo
xclbin-u55c-seer-threshold-hl: seerattention/seer_threshold_hl.xo seerattention/seer_threshold_hl_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config seerattention/seer_threshold_hl_link.cfg --temp_dir seerattention/_x.seer_threshold_hl \
		--log_dir seerattention/_x.seer_threshold_hl/logs --report_dir seerattention/_x.seer_threshold_hl/reports -o seerattention/seer_threshold_hl.xclbin $<
hls-u55c-hmt: hmt/hmt.xo
hmt/hmt.xo: hmt/hmt_recall.h
	$(TOOL) --work-dir hmt/work.xo_hmt compile --top hmt_recall_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
hls-u55c-moe-router: moe/moe_router.xo
moe/moe_router.xo: moe/moe_router.h
	$(TOOL) --work-dir moe/work.xo_moe_router compile --top moe_router_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
hls-u55c-moe-gffn: moe/moe_gffn.xo
moe/moe_gffn.xo: moe/moe_gffn.h
	$(TOOL) --work-dir moe/work.xo_moe_gffn compile --top moe_gffn_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
hls-u55c-moe: moe/moe.xo
moe/moe.xo: moe/moe_kernel.cpp moe/moe_kernel.h
	$(TOOL) --work-dir moe/work.xo_moe compile --top moe_fpga_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
hls-u55c-engram: deepseek_engram/engram.xo
deepseek_engram/engram.xo: deepseek_engram/engram.h
	$(TOOL) --work-dir deepseek_engram/work.xo_engram compile --top engram_fpga_top --platform $(PLATFORM) --clock-period 3.33 -f $< -o $@
xclbin-u55c-engram: deepseek_engram/engram.xo deepseek_engram/engram_link.cfg
	$(VPP) --link --target hw --platform $(PLATFORM) --config deepseek_engram/engram_link.cfg --temp_dir deepseek_engram/_x.engram \
		--log_dir deepseek_engram/_x.engram/logs --report_dir deepseek_engram/_x.engram/reports -o deepseek_engram/engram.xclbin $<
