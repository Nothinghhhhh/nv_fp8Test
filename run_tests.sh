#!/bin/bash

# FP8 Tensor Core Precision Test Runner
# This script automates the testing process

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_header() {
    echo -e "${BLUE}╔════════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${BLUE}║  $1${NC}"
    echo -e "${BLUE}╚════════════════════════════════════════════════════════════════╝${NC}"
}

print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check CUDA availability
check_cuda() {
    print_header "Checking CUDA Environment"
    
    if ! command -v nvcc &> /dev/null; then
        print_error "nvcc not found. Please install CUDA Toolkit."
        exit 1
    fi
    
    print_info "CUDA compiler: $(which nvcc)"
    print_info "CUDA version: $(nvcc --version | grep release | awk '{print $5}' | tr -d ',')"
    
    if ! command -v nvidia-smi &> /dev/null; then
        print_error "nvidia-smi not found. Please install NVIDIA drivers."
        exit 1
    fi
    
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
    GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1)
    print_info "GPU: $GPU_NAME"
    print_info "Compute Capability: $GPU_CC"
    
    # Check if Hopper
    if [[ "$GPU_CC" == "9.0" ]]; then
        print_info "✓ Hopper architecture detected (H100/H800)"
        HAS_HOPPER=true
    else
        print_warning "Not a Hopper GPU. FP8 Tensor Core tests may not work."
        HAS_HOPPER=false
    fi
    
    echo ""
}

# Compile programs
compile_programs() {
    print_header "Compiling Programs"
    
    # Always compile simple version
    print_info "Compiling simple version (baseline)..."
    if make simple; then
        print_info "✓ fp8_precision_test_simple compiled successfully"
    else
        print_error "Failed to compile simple version"
        exit 1
    fi
    
    # Try to compile advanced versions if on Hopper
    if [ "$HAS_HOPPER" = true ]; then
        print_info "Compiling Hopper-specific versions..."
        if make hopper 2>&1 | grep -q "error"; then
            print_warning "Some advanced versions failed to compile"
            print_warning "Will only run simple version"
            RUN_ADVANCED=false
        else
            print_info "✓ All programs compiled successfully"
            RUN_ADVANCED=true
        fi
    else
        print_info "Skipping advanced versions (not on Hopper GPU)"
        RUN_ADVANCED=false
    fi
    
    echo ""
}

# Run simple test
run_simple_test() {
    print_header "Running Baseline Test (FP32)"
    
    if [ ! -f "./fp8_precision_test_simple" ]; then
        print_error "fp8_precision_test_simple not found"
        return 1
    fi
    
    ./fp8_precision_test_simple
    echo ""
}

# Run advanced test
run_advanced_test() {
    print_header "Running Tensor Core Test (FP8)"
    
    if [ ! -f "./fp8_precision_test_v2" ]; then
        print_warning "fp8_precision_test_v2 not found, skipping"
        return 0
    fi
    
    ./fp8_precision_test_v2
    echo ""
}

# Save results
save_results() {
    print_header "Saving Results"
    
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    RESULT_FILE="test_results_${TIMESTAMP}.txt"
    
    {
        echo "=== FP8 Tensor Core Precision Test Results ==="
        echo "Date: $(date)"
        echo "GPU: $GPU_NAME"
        echo "Compute Capability: $GPU_CC"
        echo "CUDA Version: $(nvcc --version | grep release | awk '{print $5}' | tr -d ',')"
        echo ""
        echo "=== Baseline Test ==="
        ./fp8_precision_test_simple 2>&1
        
        if [ "$RUN_ADVANCED" = true ] && [ -f "./fp8_precision_test_v2" ]; then
            echo ""
            echo "=== Tensor Core Test ==="
            ./fp8_precision_test_v2 2>&1
        fi
    } > "$RESULT_FILE"
    
    print_info "Results saved to: $RESULT_FILE"
    echo ""
}

# Main execution
main() {
    echo ""
    print_header "FP8 Tensor Core Precision Test Suite"
    echo ""
    
    check_cuda
    compile_programs
    run_simple_test
    
    if [ "$RUN_ADVANCED" = true ]; then
        run_advanced_test
    fi
    
    # Ask if user wants to save results
    echo -e "${GREEN}Do you want to save results to a file? (y/n)${NC}"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        save_results
    fi
    
    print_header "Test Suite Complete"
    
    if [ "$HAS_HOPPER" = true ] && [ "$RUN_ADVANCED" = true ]; then
        print_info "All tests completed successfully!"
        echo ""
        echo "Next steps:"
        echo "  1. Review the output above"
        echo "  2. Check if +1 disappeared at K=14 (FP22) or K=24 (FP32)"
        echo "  3. Compare baseline vs Tensor Core results"
    else
        print_warning "Only baseline test was run"
        echo ""
        echo "To run full tests:"
        echo "  1. Use NVIDIA H100 or H800 GPU"
        echo "  2. Install CUDA 12.0 or higher"
        echo "  3. Run this script again"
    fi
    
    echo ""
}

# Run main
main

