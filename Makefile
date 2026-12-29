# ============================================================================
# Hy4.1-flash SM120 Clean-Room C++17 / CUDA Build System
#   - Standalone: ZERO CUTLASS, ZERO NCCL, ZERO CMake required
#   - Works on both Linux host CUDA 12.8 (/usr/local/cuda-12.8) and
#     container CUDA 13.0 (/usr/local/cuda) with -arch=sm_120a
#   - Auto-detects libnuma-dev (falls back to Linux SYS_mbind / dlopen)
#   - Enforces Blackwell SASS audit gate (0 LOCAL/STACK spills, 0 odd-UR LDGSTS)
# ============================================================================

SHELL := /bin/bash

# Auto-detect CUDA_HOME (prefers /usr/local/cuda, falls back to /usr/local/cuda-12.8)
ifndef CUDA_HOME
  ifneq ($(wildcard /usr/local/cuda/bin/nvcc),)
    CUDA_HOME := /usr/local/cuda
  else ifneq ($(wildcard /usr/local/cuda-12.8/bin/nvcc),)
    CUDA_HOME := /usr/local/cuda-12.8
  else
    CUDA_HOME := $(shell dirname $$(dirname $$(which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)))
  endif
endif

NVCC     := $(CUDA_HOME)/bin/nvcc
CUOBJDUMP := $(CUDA_HOME)/bin/cuobjdump
CXX      ?= g++
ARCH     ?= sm_120a

# Detect optional libnuma-dev headers (falls back to dlopen/SYS_mbind when numa.h is absent)
HAS_NUMA_H := $(shell test -f /usr/include/numa.h && echo 1 || echo 0)
ifeq ($(HAS_NUMA_H),1)
  NUMA_DEFS := -DHY41_HAS_NUMA_H=1
  NUMA_LIBS := -lnuma
else
  NUMA_DEFS := -DHY41_HAS_NUMA_H=0
  NUMA_LIBS :=
endif

INCLUDES := -Iinclude -I$(CUDA_HOME)/include
COMMON_DEFS := $(NUMA_DEFS)

# Strict IEEE FP32/BF16 parity (no --use_fast_math!) for TVD=0 oracle exactness
CXXFLAGS := -O3 -std=c++17 -march=native -Wall -Wextra -Wno-unused-parameter -fPIC $(INCLUDES) $(COMMON_DEFS)
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) \
             --expt-relaxed-constexpr \
             -Xcompiler "-O3 -Wall -Wextra -Wno-unused-parameter -fPIC" \
             -Xptxas "-v -warn-spills" \
             -lineinfo $(INCLUDES) $(COMMON_DEFS)

LDFLAGS := -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 \
           -lcublasLt -lcudart -lcuda -lpthread -ldl $(NUMA_LIBS)

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj
BIN_DIR   := $(BUILD_DIR)/bin

# ----------------------------------------------------------------------------
# Object Groups (Aligned 1:1 with the 4 Disjoint Phase 1 Swarm Coder Slices)
# ----------------------------------------------------------------------------

# Slice 1 (coder-core): core + weights + BAR1-safe P2P
CORE_OBJS := \
	$(OBJ_DIR)/core/config.o \
	$(OBJ_DIR)/core/cuda_check.o \
	$(OBJ_DIR)/core/arena.o

WEIGHT_OBJS := \
	$(OBJ_DIR)/weights/safetensors.o \
	$(OBJ_DIR)/weights/loader.o

COMM_OBJS := \
	$(OBJ_DIR)/kernels/p2p_comm.o

# Slice 2 (coder-gemm): cuBLASLt NVFP4/BF16/FP32 + Warp-GEMV + iHC/Norm/RoPE + lm_head
GEMM_OBJS := \
	$(OBJ_DIR)/kernels/cublaslt_nvfp4.o \
	$(OBJ_DIR)/kernels/nvfp4_gemv.o \
	$(OBJ_DIR)/kernels/norm_rope_ihc.o \
	$(OBJ_DIR)/kernels/lm_head_sample.o

# Slice 3 (coder-attn): SWA + IndexPool FWHT/Top-511 + Sparse MLA + KVPool
ATTN_OBJS := \
	$(OBJ_DIR)/kernels/swa_prefill.o \
	$(OBJ_DIR)/kernels/indexer_topk.o \
	$(OBJ_DIR)/kernels/sparse_mla.o \
	$(OBJ_DIR)/runtime/kv_pool.o

# Slice 4 (coder-engram-model): NUMA-0 Engram host + GPU apply + 42L model + CLI
ENGRAM_OBJS := \
	$(OBJ_DIR)/runtime/engram_host.o \
	$(OBJ_DIR)/kernels/engram.o

MODEL_OBJS := \
	$(OBJ_DIR)/model/hy41_layer.o \
	$(OBJ_DIR)/model/hy41_model.o

# Optional Phase 2/3 objects auto-included when present (zero breakage before files land!)
OPT_CU_SRCS  := $(wildcard src/kernels/moe_grouped_nvfp4.cu src/kernels/dfly_kernels.cu)
OPT_CPP_SRCS := $(wildcard src/core/tokenizer.cpp src/runtime/prefix_cache.cpp src/model/hy41_dfly.cpp src/model/hy41_sp2.cpp src/model/dfly.cpp src/runtime/cuda_graph.cpp src/runtime/scheduler.cpp src/runtime/tokenizer.cpp src/server/http_server.cpp)
OPT_OBJS     := $(patsubst src/%.cu,$(OBJ_DIR)/%.o,$(OPT_CU_SRCS)) \
                $(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(OPT_CPP_SRCS))

ENGINE_OBJS := $(CORE_OBJS) $(WEIGHT_OBJS) $(COMM_OBJS) $(GEMM_OBJS) $(ATTN_OBJS) $(ENGRAM_OBJS) $(MODEL_OBJS) $(OPT_OBJS)
ALL_CU_OBJS := $(COMM_OBJS) $(GEMM_OBJS) \
               $(OBJ_DIR)/kernels/swa_prefill.o \
               $(OBJ_DIR)/kernels/indexer_topk.o \
               $(OBJ_DIR)/kernels/sparse_mla.o \
               $(OBJ_DIR)/kernels/engram.o \
               $(patsubst src/%.cu,$(OBJ_DIR)/%.o,$(OPT_CU_SRCS))

HEADERS := $(wildcard include/hy41/*.h src/kernels/*.cuh)

# ----------------------------------------------------------------------------
# Top-Level Targets
# ----------------------------------------------------------------------------
.PHONY: all tests clean audit-sass info \
        hy41_sm120 test_p2p_bar1 test_nvfp4_parity test_swa_mla_sink test_engram_mailbox test_oracle_tvd0 \
        test_moe_ptx_bench test_dfly_parity test_server_tokenizer

all: hy41_sm120 tests

tests: test_p2p_bar1 test_nvfp4_parity test_swa_mla_sink test_engram_mailbox test_oracle_tvd0

info:
	@echo "CUDA_HOME   = $(CUDA_HOME)"
	@echo "NVCC        = $(NVCC) ($$($(NVCC) --version | tail -n 1))"
	@echo "CXX         = $(CXX) ($$($(CXX) --version | head -n 1))"
	@echo "ARCH        = $(ARCH)"
	@echo "HAS_NUMA_H  = $(HAS_NUMA_H)"

# Pattern rules
$(OBJ_DIR)/%.o: src/%.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: src/%.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJ_DIR)/tests/%.o: tests/%.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/tests/%.o: tests/%.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# ----------------------------------------------------------------------------
# Binaries (Each Phase 1 Unit Test Links Minimal Dependencies for Parallel Dev!)
# ----------------------------------------------------------------------------

# Main CLI binary
hy41_sm120: $(BIN_DIR)/hy41_sm120
$(BIN_DIR)/hy41_sm120: $(ENGINE_OBJS) $(OBJ_DIR)/server/main.o
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# Slice 1 Unit Test: Dual-GPU P2P + GPU 1 BAR1 < 64 MiB Audit
test_p2p_bar1: $(BIN_DIR)/test_p2p_bar1
$(BIN_DIR)/test_p2p_bar1: $(CORE_OBJS) $(COMM_OBJS) $(OBJ_DIR)/tests/test_p2p_bar1.o
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# Slice 2 Unit Test: cuBLASLt NVFP4 vs Warp-GEMV vs FP32 ref (incl. L0 ws2, iHC, RoPE)
test_nvfp4_parity: $(BIN_DIR)/test_nvfp4_parity
$(BIN_DIR)/test_nvfp4_parity: $(CORE_OBJS) $(GEMM_OBJS) $(OBJ_DIR)/tests/test_nvfp4_parity.o
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# Slice 3 Unit Test: fp8_ds_mla KV + SWA-512 + IndexPool FWHT + Radix Top-511 + Sparse MLA + Sink
PREFIX_CACHE_OBJ := $(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(wildcard src/runtime/prefix_cache.cpp))
test_swa_mla_sink: $(BIN_DIR)/test_swa_mla_sink
$(BIN_DIR)/test_swa_mla_sink: $(CORE_OBJS) $(ATTN_OBJS) $(PREFIX_CACHE_OBJ) $(OBJ_DIR)/tests/test_swa_mla_sink.o
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# Slice 4 Unit Test: NUMA-0 Engram hash + FP8*inv_scale + FLT_EPSILON 4-stream iHC gate
test_engram_mailbox: $(BIN_DIR)/test_engram_mailbox
$(BIN_DIR)/test_engram_mailbox: $(CORE_OBJS) $(OBJ_DIR)/weights/safetensors.o $(OBJ_DIR)/kernels/cublaslt_nvfp4.o $(ENGRAM_OBJS) $(OBJ_DIR)/tests/test_engram_mailbox.o
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# End-to-End Phase 1 Gate: TVD=0 vs golden_greedy.json & 14-tensor golden_layers.npz
test_oracle_tvd0: $(BIN_DIR)/test_oracle_tvd0
$(BIN_DIR)/test_oracle_tvd0: $(ENGINE_OBJS) $(OBJ_DIR)/tests/test_oracle_tvd0.o
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# Phase 2 Benchmark & Parity Gate: Persistent SM120 PTX mxf4nvf4 CSR Grouped MoE
MOE_PTX_OBJ := $(patsubst src/%.cu,$(OBJ_DIR)/%.o,$(wildcard src/kernels/moe_grouped_nvfp4.cu))
test_moe_ptx_bench: $(BIN_DIR)/test_moe_ptx_bench
$(BIN_DIR)/test_moe_ptx_bench: $(CORE_OBJS) $(GEMM_OBJS) $(MOE_PTX_OBJ) $(OBJ_DIR)/tests/test_moe_ptx_bench.o
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# Phase 2/3 Parity Gate: DFly2.1 5-Layer Drafter + fuse012 + Logit Correction + Greedy Verify
test_dfly_parity: $(BIN_DIR)/test_dfly_parity
$(BIN_DIR)/test_dfly_parity: $(ENGINE_OBJS) $(OBJ_DIR)/tests/test_dfly_parity.o
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# Phase 3 Pure-CPU Host Unit Test: Tokenizer + hy_v4 Chat Template + Stream Parser + Prefix Cache + HTTP/SSE
# Compiles natively on macOS/Linux CPU with ZERO CUDA headers or GPU libraries required!
CPU_CXXFLAGS  := -O2 -std=c++17 -Wall -Wextra -Werror -Wno-unused-parameter -DHY41_CPU_ONLY=1 -Iinclude -Isrc/core
CPU_LDFLAGS   := -lpthread
CPU_TEST_SRCS := $(wildcard src/core/tokenizer.cpp src/runtime/prefix_cache.cpp src/server/http_server.cpp tests/test_server_tokenizer.cpp)
test_server_tokenizer: $(BIN_DIR)/test_server_tokenizer
$(BIN_DIR)/test_server_tokenizer: $(CPU_TEST_SRCS) $(HEADERS)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CPU_CXXFLAGS) $(CPU_TEST_SRCS) -o $@ $(CPU_LDFLAGS)

# ----------------------------------------------------------------------------
# Blackwell SM120 SASS Safety Gate:
#   1) 0 LOCAL / 0 STACK register spills across all active CUDA kernels
#   2) 0 odd-UR LDGSTS instructions (never attach .L2::cache_hint to cp.async!)
# ----------------------------------------------------------------------------
audit-sass:
	@set -euo pipefail; \
	OBJS=$$(find $(OBJ_DIR)/kernels -name '*.o' 2>/dev/null || true); \
	if [ -z "$$OBJS" ]; then echo "[audit-sass] No kernel .o files built yet."; exit 1; fi; \
	FAIL=0; \
	for obj in $$OBJS; do \
		echo "=== Auditing $$obj ==="; \
		RES=$$($(CUOBJDUMP) --dump-resource-usage "$$obj" 2>&1 || true); \
		if echo "$$RES" | grep -E 'LOCAL:[[:space:]]*[1-9]|STACK:[[:space:]]*[1-9]' >/dev/null; then \
			echo "[FAIL] Register spill detected in $$obj:"; \
			echo "$$RES" | grep -B1 -E 'LOCAL:[[:space:]]*[1-9]|STACK:[[:space:]]*[1-9]'; \
			FAIL=1; \
		fi; \
		ODD=$$($(CUOBJDUMP) --dump-sass "$$obj" 2>&1 | grep -E 'LDGSTS.*desc\[UR([0-9]*[13579])\]' || true); \
		if [ -n "$$ODD" ]; then \
			echo "[FAIL] Odd-UR LDGSTS detected in $$obj (remove .L2::cache_hint from cp.async!):"; \
			echo "$$ODD" | head -n 20; \
			FAIL=1; \
		fi; \
	done; \
	if [ "$$FAIL" -ne 0 ]; then \
		echo "[audit-sass] FAILED!"; exit 1; \
	fi; \
	echo "[audit-sass] PASS: 0 LOCAL/STACK spills and 0 odd-UR LDGSTS across all compiled kernels."

clean:
	rm -rf $(BUILD_DIR)
