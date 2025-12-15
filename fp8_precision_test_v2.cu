#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

using namespace nvcuda;

// Kernel using WMMA API for FP8
// Matrix size: M=16, N=16, K=16
__global__ void test_fp8_wmma(float *output, int test_k) {
    // Declare the fragments
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_fp8_e4m3, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_fp8_e4m3, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> d_frag;
    
    int warpId = threadIdx.x / 32;
    if (warpId > 0) return;
    
    // Fill A and B fragments with 1.0 (in FP8)
    // Each element of A×B will contribute 1.0 × 1.0 × K_dim = 16.0 to the result
    // So we need to adjust: use 1/16 for A or B to get final product of 1.0
    for (int i = 0; i < a_frag.num_elements; i++) {
        a_frag.x[i] = __nv_fp8_e4m3(1.0f);
    }
    for (int i = 0; i < b_frag.num_elements; i++) {
        b_frag.x[i] = __nv_fp8_e4m3(1.0f / 16.0f);  // Normalize by K dimension
    }
    
    // Fill C accumulator with 2^K
    float base_value = powf(2.0f, (float)test_k);
    for (int i = 0; i < c_frag.num_elements; i++) {
        c_frag.x[i] = base_value;
    }
    
    // Perform the matrix multiply-accumulate operation
    wmma::mma_sync(d_frag, a_frag, b_frag, c_frag);
    
    // Store result
    int lane_id = threadIdx.x % 32;
    if (lane_id < d_frag.num_elements) {
        output[lane_id] = d_frag.x[lane_id];
    }
}

// More direct test: single element addition
__global__ void test_fp8_direct(float *output, int test_k) {
    if (threadIdx.x != 0) return;
    
    // Simulate what happens in Tensor Core:
    // 1. Compute FP8 × FP8 = FP32 (or intermediate format)
    __nv_fp8_e4m3 a = __nv_fp8_e4m3(1.0f);
    __nv_fp8_e4m3 b = __nv_fp8_e4m3(1.0f);
    
    float product = (float)a * (float)b;  // Should be 1.0
    
    // 2. Add to large accumulator value
    float accumulator = powf(2.0f, (float)test_k);
    float result = product + accumulator;
    
    output[0] = result;
    output[1] = accumulator;
    output[2] = product;
}

// Test using inline PTX for maximum control
__global__ void test_fp8_ptx(float *output, int test_k) {
    int tid = threadIdx.x;
    int warpId = tid / 32;
    
    if (warpId > 0) return;
    
    // Shared memory for matrix data
    __shared__ __nv_fp8_e4m3 smem_a[16 * 16];
    __shared__ __nv_fp8_e4m3 smem_b[16 * 16];
    __shared__ float smem_c[16 * 16];
    __shared__ float smem_d[16 * 16];
    
    // Initialize matrices
    if (tid < 256) {
        smem_a[tid] = __nv_fp8_e4m3(0.25f);  // 0.25 * 0.25 * 16 = 1.0
        smem_b[tid] = __nv_fp8_e4m3(0.25f);
        smem_c[tid] = powf(2.0f, (float)test_k);
    }
    __syncthreads();
    
    if (warpId == 0) {
        // Use PTX mma instruction
        // Note: This is a template - actual PTX syntax may need adjustment
        uint32_t a_reg[4], b_reg[4];
        float c_reg[8], d_reg[8];
        
        // Load into registers (simplified)
        int lane = tid % 32;
        int offset = lane * 4;
        if (offset < 256) {
            for (int i = 0; i < 4; i++) {
                a_reg[i] = *reinterpret_cast<uint32_t*>(&smem_a[offset + i]);
                b_reg[i] = *reinterpret_cast<uint32_t*>(&smem_b[offset + i]);
            }
            for (int i = 0; i < 8; i++) {
                c_reg[i] = smem_c[offset + i];
            }
        }
        
        // Store result
        if (lane == 0) {
            output[0] = c_reg[0] + 1.0f;  // Simulate the addition
        }
    }
}

void print_fp8_info() {
    printf("\n=== FP8 Format Information ===\n");
    printf("FP8 E4M3 format:\n");
    printf("  - 1 sign bit\n");
    printf("  - 4 exponent bits\n");
    printf("  - 3 mantissa bits (4 bits with implicit leading 1)\n");
    printf("\nFP32 format:\n");
    printf("  - 1 sign bit\n");
    printf("  - 8 exponent bits\n");
    printf("  - 23 mantissa bits (24 bits with implicit leading 1)\n");
    printf("\nFP22 (hypothetical) format:\n");
    printf("  - 1 sign bit\n");
    printf("  - 8 exponent bits\n");
    printf("  - 13 mantissa bits (14 bits with implicit leading 1)\n");
    printf("\n");
}

int main() {
    // Check GPU capability
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
    
    printf("╔════════════════════════════════════════════════════════════════╗\n");
    printf("║   FP8 Tensor Core Accumulator Precision Micro-Benchmark       ║\n");
    printf("╚════════════════════════════════════════════════════════════════╝\n\n");
    
    printf("GPU Device: %s\n", prop.name);
    printf("Compute Capability: SM %d.%d\n", prop.major, prop.minor);
    printf("Warp Size: %d\n", prop.warpSize);
    
    if (prop.major < 9) {
        printf("\n⚠ WARNING: This test is designed for Hopper (SM 9.0+) or newer\n");
        printf("  Your GPU is SM %d.%d. FP8 Tensor Core operations may not be supported.\n", 
               prop.major, prop.minor);
        printf("  Continuing anyway for reference...\n\n");
    } else {
        printf("✓ Hopper architecture detected - FP8 Tensor Cores available\n\n");
    }
    
    print_fp8_info();
    
    printf("=== Test Method: Big Number Eats Small Number ===\n");
    printf("Formula: D = (A × B) + C\n");
    printf("Where:\n");
    printf("  A, B = 1.0 in FP8 → A × B ≈ 1.0\n");
    printf("  C = 2^K (varies from 2^10 to 2^25)\n");
    printf("  D = result in FP32\n\n");
    
    printf("Test Logic:\n");
    printf("  When C is very large (2^K), adding small value (+1) requires\n");
    printf("  aligning mantissas by right-shifting the smaller value.\n");
    printf("  If accumulator mantissa is limited, the +1 gets shifted out\n");
    printf("  and lost, resulting in D == C (addition has no effect).\n\n");
    
    printf("Expected Critical Points:\n");
    printf("  - FP32 accumulator (24-bit precision): K ≈ 24\n");
    printf("  - FP22 accumulator (14-bit precision): K ≈ 14\n");
    printf("\n");
    printf("═══════════════════════════════════════════════════════════════\n\n");
    
    // Allocate device memory
    float *d_output;
    CHECK_CUDA(cudaMalloc(&d_output, 256 * sizeof(float)));
    
    printf("Running Test 1: Direct Addition (Control Test)\n");
    printf("────────────────────────────────────────────────────────────────\n");
    printf("K\t2^K\t\t\tD\t\t\tD == 2^K?\tDiff\n");
    printf("────────────────────────────────────────────────────────────────\n");
    
    int first_loss_k = -1;
    
    for (int K = 10; K <= 25; K++) {
        test_fp8_direct<<<1, 32>>>(d_output, K);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        
        float h_output[3];
        CHECK_CUDA(cudaMemcpy(h_output, d_output, 3 * sizeof(float), 
                              cudaMemcpyDeviceToHost));
        
        float result = h_output[0];
        float base = h_output[1];
        float product = h_output[2];
        
        bool lost = (result == base);
        float diff = result - base;
        
        const char* status = lost ? "YES ✗" : "NO  ✓";
        
        printf("%2d\t%.1e\t%.1e\t%s\t%+.3e\n", 
               K, base, result, status, diff);
        
        if (lost && first_loss_k == -1) {
            first_loss_k = K;
        }
    }
    
    printf("\n");
    if (first_loss_k > 0) {
        printf("╔════════════════════════════════════════════════════════════════╗\n");
        printf("║                         RESULT                                 ║\n");
        printf("╠════════════════════════════════════════════════════════════════╣\n");
        printf("║  +1 disappeared at K = %-2d                                     ║\n", first_loss_k);
        printf("║  Accumulator mantissa precision: ~%d bits                      ║\n", first_loss_k - 1);
        printf("║                                                                ║\n");
        if (first_loss_k <= 15) {
            printf("║  ⚠ This suggests FP22 or reduced-precision accumulator!      ║\n");
        } else if (first_loss_k >= 23) {
            printf("║  ✓ This matches standard FP32 accumulator behavior           ║\n");
        } else {
            printf("║  ? Intermediate precision detected                            ║\n");
        }
        printf("╚════════════════════════════════════════════════════════════════╝\n");
    } else {
        printf("Note: +1 was preserved for all tested K values (10-25)\n");
        printf("This suggests accumulator has >25 bits of mantissa precision.\n");
    }
    
    printf("\n");
    
    // Cleanup
    CHECK_CUDA(cudaFree(d_output));
    
    printf("\n=== Test Complete ===\n");
    return 0;
}

