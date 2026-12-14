# HeteroLLM toolchain build
#
#   make            build the kernel library, the Python extension and hl_count
#   make test       C++ unit tests + Python tests
#   make PYTHON=/path/to/python ...   choose the interpreter (needs numpy, pybind11, pytest)
#
# Everything is plain g++ (no CMake). Hardware backends are added with
# HIP=1 / XRT=1 in later milestones.

CXX      ?= g++
PYTHON   ?= python3
OPT      ?= -O2
CXXFLAGS ?= -std=c++17 $(OPT) -g -Wall -Wextra -fPIC
INC      := -Ifrontend/include -Iruntime/include -Ilibrary
HIP      ?= 0
TAPA     ?= 0

# Hardware backends: HIP=1 adds the HIP dense handler and native GPU kernels,
# TAPA=1 the TAPA dataflow handler and native FPGA kernels (csim without a bitstream).
ROCM_PATH     ?= /opt/rocm
HIPCC         ?= $(ROCM_PATH)/bin/hipcc
TAPA_PREFIX   ?= $(HOME)/.rapidstream-tapa/usr
VITIS_HLS_INC ?= $(or $(HLS_INCLUDE),/mnt/software/xilinx/Vitis/2024.2/include)
KERNELS       ?= ../kernels
DEFS     :=
HW_OBJS  :=
LDLIBS   :=
BUILD    := build$(if $(filter 1,$(HIP)),-hip)$(if $(filter 1,$(TAPA)),-tapa)
ifeq ($(HIP),1)
  DEFS    += -DHETEROLLM_WITH_HIP
  HIP_SRCS := runtime/hip/hip_device.cpp $(wildcard library/hip/*.cpp)
  HW_OBJS += $(patsubst %.cpp,$(BUILD)/%.o,$(HIP_SRCS))
  LDLIBS  += -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lrocblas -lamdhip64
endif
ifeq ($(TAPA),1)
  DEFS    += -DHETEROLLM_WITH_TAPA
  TAPA_FLAGS := -isystem $(TAPA_PREFIX)/include -isystem $(VITIS_HLS_INC) -I$(KERNELS)/dsa_indexer -I$(KERNELS)/bm25 -I$(KERNELS)/lserve -I$(KERNELS)/seerattention -I$(KERNELS)/deepseek_engram -I$(KERNELS)/moe -I$(KERNELS)/hmt \
                -Wno-attributes -Wno-unknown-pragmas -Wno-unused-label -Wno-unused-parameter
  HW_OBJS += $(patsubst %.cpp,$(BUILD)/%.o,$(wildcard library/fpga/*.cpp))
  XRT_PATH ?= /opt/xilinx/xrt
  TAPA_FLAGS += -isystem $(XRT_PATH)/include
  LDLIBS  += -L$(TAPA_PREFIX)/lib -Wl,-rpath,$(TAPA_PREFIX)/lib -ltapa -lcontext -lthread -lfrt -lglog -lgflags \
             -lOpenCL -ltinyxml2 -lyaml-cpp -lstdc++fs -L$(XRT_PATH)/lib -Wl,-rpath,$(XRT_PATH)/lib -lxrt_coreutil -luuid
endif

LIB_SRCS := $(wildcard library/*.cpp) runtime/devices.cpp
LIB_OBJS := $(patsubst %.cpp,$(BUILD)/%.o,$(LIB_SRCS))
LIBA     := $(BUILD)/libheterollm.a
HEADERS  := $(wildcard frontend/include/heterollm/*.h runtime/include/heterollm/runtime/*.h library/*.h library/fpga/*.h)

# Performance counting build: library sources with injected counters (functional definitions only).
COUNT_SRCS := $(patsubst library/%.cpp,build/count/%.cpp,$(wildcard library/*.cpp))
COUNT_OBJS := $(COUNT_SRCS:.cpp=.o) build/count/devices.o
HL_COUNT   := build/hl_count

TEST_SRCS := $(wildcard tests/cpp/*.cpp)
TEST_BIN  := $(BUILD)/heterollm_tests

PYEXT_SUFFIX = $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYEXT        = python/heterollm/_C$(PYEXT_SUFFIX)

.PHONY: all lib python count examples stream test test-cpp test-python clean

all: lib python count

lib: $(LIBA)
python: $(PYEXT)
count: $(HL_COUNT)

$(BUILD)/%.o: %.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(DEFS) $(INC) -c $< -o $@

$(BUILD)/library/hip/%.o: library/hip/%.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(HIPCC) -std=c++17 $(OPT) -fPIC --offload-arch=gfx90a $(DEFS) $(INC) -Wno-unused-result -c $< -o $@

$(BUILD)/runtime/hip/%.o: runtime/hip/%.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(HIPCC) -std=c++17 $(OPT) -fPIC --offload-arch=gfx90a $(DEFS) $(INC) -c $< -o $@

$(BUILD)/library/fpga/%.o: library/fpga/%.cpp $(HEADERS) $(wildcard $(KERNELS)/*/*.h $(KERNELS)/moe/moe_kernel.cpp)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(DEFS) $(INC) $(TAPA_FLAGS) -c $< -o $@

$(LIBA): $(LIB_OBJS) $(HW_OBJS)
	ar rcs $@ $^

# ---- code injection + counting driver ---------------------------------------
build/count/%.cpp: library/%.cpp tools/inject_counters.py
	@mkdir -p $(dir $@)
	$(PYTHON) tools/inject_counters.py $< $@

build/count/%.o: build/count/%.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

build/count/devices.o: runtime/devices.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(HL_COUNT): tools/hl_count.cpp $(COUNT_OBJS) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(INC) tools/hl_count.cpp $(COUNT_OBJS) -o $@

# ---- Python deployment interface (pybind11) ---------------------------------
$(PYEXT): runtime/bindings/_C.cpp $(LIBA) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(DEFS) -shared $(INC) $$($(PYTHON) -m pybind11 --includes) $< $(LIBA) $(LDLIBS) -o $@

# ---- examples -----------------------------------------------------------------
examples: $(BUILD)/custom_mpp

$(BUILD)/custom_mpp: examples/custom_mpp.cpp $(LIBA) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(DEFS) $(INC) $< $(LIBA) $(LDLIBS) -o $@

# ---- token-stream benchmark (runtime/stream.h) ----------------------------------
stream: $(BUILD)/hl_stream

$(BUILD)/hl_stream: tools/hl_stream.cpp $(LIBA) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(DEFS) $(INC) $< $(LIBA) $(LDLIBS) -o $@

# ---- tests --------------------------------------------------------------------
# Hardware tests (tests/hw) are built with HIP=1 and/or TAPA=1.
HW_TEST_SRCS := $(if $(filter 1,$(HIP) $(TAPA)),$(wildcard tests/hw/*.cpp))
$(TEST_BIN): $(TEST_SRCS) $(HW_TEST_SRCS) $(LIBA) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(DEFS) $(INC) -Ithird_party $(TEST_SRCS) $(HW_TEST_SRCS) $(LIBA) $(LDLIBS) -o $@

test: test-cpp test-python

test-cpp: $(TEST_BIN)
	./$(TEST_BIN)

test-python: $(PYEXT) $(HL_COUNT)
	PYTHONPATH=$(CURDIR)/python HETEROLLM_HL_COUNT=$(CURDIR)/$(HL_COUNT) $(PYTHON) -m pytest -q tests/python

clean:
	rm -rf build build-hip build-tapa build-hip-tapa python/heterollm/_C*.so
