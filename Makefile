# Makefile for FP8 Tensor Core Precision Test
# Requires CUDA 12.0+ and Hopper (SM 9.0+) GPU

NVCC = nvcc
CUDA_ARCH = sm_90  # Hopper architecture
CUDA_FLAGS = -arch=$(CUDA_ARCH) -O3 -std=c++17

# Targets
TARGETS = fp8_precision_test fp8_precision_test_v2 fp8_precision_test_simple

all: $(TARGETS)

# Simple version works on any CUDA-capable GPU
simple: fp8_precision_test_simple

fp8_precision_test: fp8_precision_test.cu
	$(NVCC) $(CUDA_FLAGS) -o $@ $<

fp8_precision_test_v2: fp8_precision_test_v2.cu
	$(NVCC) $(CUDA_FLAGS) -o $@ $<

fp8_precision_test_simple: fp8_precision_test_simple.cu
	$(NVCC) -arch=sm_60 -O3 -std=c++11 -o $@ $<

# For Ada Lovelace (RTX 4090, etc) - SM 8.9
ada:
	$(MAKE) CUDA_ARCH=sm_89 all

# For Ampere (A100, RTX 3090, etc) - SM 8.0/8.6
ampere:
	$(MAKE) CUDA_ARCH=sm_80 all

# For Hopper (H100, H800) - SM 9.0
hopper:
	$(MAKE) CUDA_ARCH=sm_90 all

clean:
	rm -f $(TARGETS) *.o

run: fp8_precision_test_simple
	@echo "Running simple version (works on any GPU)..."
	./fp8_precision_test_simple

run-v2: fp8_precision_test_v2
	@echo "Running advanced version (requires Hopper GPU)..."
	./fp8_precision_test_v2

run-all: $(TARGETS)
	@echo "\n=== Running Simple Version ==="
	-./fp8_precision_test_simple
	@echo "\n=== Running Advanced Version ==="
	-./fp8_precision_test_v2

info:
	@echo "CUDA Compiler: $(shell which $(NVCC))"
	@echo "CUDA Version: $(shell $(NVCC) --version | grep release | awk '{print $$5}')"
	@echo "Target Architecture: $(CUDA_ARCH)"
	@nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader

help:
	@echo "Available targets:"
	@echo ""
	@echo "Build:"
	@echo "  make all        - Build all test programs"
	@echo "  make simple     - Build simple version (works on any GPU)"
	@echo "  make hopper     - Build for Hopper architecture (H100/H800)"
	@echo "  make ada        - Build for Ada Lovelace (RTX 40 series)"
	@echo "  make ampere     - Build for Ampere (A100, RTX 30 series)"
	@echo ""
	@echo "Run:"
	@echo "  make run        - Run simple test (baseline FP32 test)"
	@echo "  make run-v2     - Run advanced test (FP8 Tensor Core test)"
	@echo "  make run-all    - Run all tests"
	@echo ""
	@echo "Info:"
	@echo "  make info       - Show CUDA and GPU information"
	@echo "  make clean      - Remove built binaries"

.PHONY: all clean run info help ada ampere hopper

