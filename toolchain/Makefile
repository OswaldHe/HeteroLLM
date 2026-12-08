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
BUILD    := build

LIB_SRCS := $(wildcard library/*.cpp)
LIB_OBJS := $(patsubst library/%.cpp,$(BUILD)/library/%.o,$(LIB_SRCS))
LIBA     := $(BUILD)/libheterollm.a
HEADERS  := $(wildcard frontend/include/heterollm/*.h runtime/include/heterollm/runtime/*.h library/*.h)

# Performance counting build: library sources with injected counters.
COUNT_SRCS := $(patsubst library/%.cpp,$(BUILD)/count/%.cpp,$(LIB_SRCS))
COUNT_OBJS := $(COUNT_SRCS:.cpp=.o)
HL_COUNT   := $(BUILD)/hl_count

TEST_SRCS := $(wildcard tests/cpp/*.cpp)
TEST_BIN  := $(BUILD)/heterollm_tests

PYEXT_SUFFIX = $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYEXT        = python/heterollm/_C$(PYEXT_SUFFIX)

.PHONY: all lib python count examples test test-cpp test-python clean

all: lib python count

lib: $(LIBA)
python: $(PYEXT)
count: $(HL_COUNT)

$(BUILD)/library/%.o: library/%.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(LIBA): $(LIB_OBJS)
	ar rcs $@ $^

# ---- code injection + counting driver ---------------------------------------
$(BUILD)/count/%.cpp: library/%.cpp tools/inject_counters.py
	@mkdir -p $(dir $@)
	$(PYTHON) tools/inject_counters.py $< $@

$(BUILD)/count/%.o: $(BUILD)/count/%.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(HL_COUNT): tools/hl_count.cpp $(COUNT_OBJS) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(INC) tools/hl_count.cpp $(COUNT_OBJS) -o $@

# ---- Python deployment interface (pybind11) ---------------------------------
$(PYEXT): runtime/bindings/_C.cpp $(LIBA) $(HEADERS)
	$(CXX) $(CXXFLAGS) -shared $(INC) $$($(PYTHON) -m pybind11 --includes) $< $(LIBA) -o $@

# ---- examples -----------------------------------------------------------------
examples: $(BUILD)/custom_mpp

$(BUILD)/custom_mpp: examples/custom_mpp.cpp $(LIBA) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(INC) $< $(LIBA) -o $@

# ---- tests --------------------------------------------------------------------
$(TEST_BIN): $(TEST_SRCS) $(LIBA) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(INC) -Ithird_party $(TEST_SRCS) $(LIBA) -o $@

test: test-cpp test-python

test-cpp: $(TEST_BIN)
	./$(TEST_BIN)

test-python: $(PYEXT) $(HL_COUNT)
	PYTHONPATH=$(CURDIR)/python HETEROLLM_HL_COUNT=$(CURDIR)/$(HL_COUNT) $(PYTHON) -m pytest -q tests/python

clean:
	rm -rf $(BUILD)/library $(BUILD)/count $(LIBA) $(HL_COUNT) $(TEST_BIN) $(BUILD)/custom_mpp python/heterollm/_C*.so
