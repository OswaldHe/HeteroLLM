TOOL=tapa
HIP_TOOL=hipcc
ROCM_LIB=/opt/rocm/lib
TOP=indexer_top
FLAGS=-std=c++17 -Wno-attributes -Wno-unknown-pragmas -Wno-unused-label -isystem /home/oswaldhe/.rapidstream-tapa/usr/include -isystem /mnt/software/xilinx/Vitis_HLS/2023.2/include 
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