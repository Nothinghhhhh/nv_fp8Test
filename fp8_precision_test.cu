#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mma.h>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Kernel using PTX mma instruction for FP8 E4M3
// Matrix dimensions: M=16, N=8, K=16 (standard for FP8 Tensor Core)
__global__ void test_fp8_accumulator_precision(float *results, int test_k) {
    // Use warp-level primitives
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    
    if (warp_id > 0) return;  // Only use first warp
    
    // Allocate fragments
    // For m16n8k16: A is 16x16, B is 16x8, C/D is 16x8
    __nv_fp8_e4m3 frag_a[4];  // 4 FP8 values per thread for A
    __nv_fp8_e4m3 frag_b[2];  // 2 FP8 values per thread for B
    float frag_c[4];           // 4 FP32 values per thread for C accumulator
    float frag_d[4];           // 4 FP32 values per thread for D output
    
    // Initialize A and B fragments to 1.0 in FP8
    // This will give us A×B = 1.0
    __nv_fp8_e4m3 one_fp8 = __nv_fp8_e4m3(1.0f);
    for (int i = 0; i < 4; i++) frag_a[i] = one_fp8;
    for (int i = 0; i < 2; i++) frag_b[i] = one_fp8;
    
    // Initialize C accumulator to 2^K
    float base_value = powf(2.0f, (float)test_k);
    for (int i = 0; i < 4; i++) frag_c[i] = base_value;
    
    // Perform Tensor Core operation: D = A×B + C
    // Using PTX mma.sync instruction
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(frag_d[0]), "=f"(frag_d[1]), "=f"(frag_d[2]), "=f"(frag_d[3])
        : "r"(*reinterpret_cast<unsigned*>(&frag_a[0])),
          "r"(*reinterpret_cast<unsigned*>(&frag_a[1])),
          "r"(*reinterpret_cast<unsigned*>(&frag_a[2])),
          "r"(*reinterpret_cast<unsigned*>(&frag_a[3])),
          "r"(*reinterpret_cast<unsigned*>(&frag_b[0])),
          "r"(*reinterpret_cast<unsigned*>(&frag_b[1])),
          "f"(frag_c[0]), "f"(frag_c[1]), "f"(frag_c[2]), "f"(frag_c[3])
    );
    
    // Store results (each thread stores its fragment)
    if (lane_id < 4) {
        results[lane_id] = frag_d[lane_id];
    }
}

// Alternative kernel using simpler approach with matrix layout
__global__ void test_fp8_simple(float *d_output, const __nv_fp8_e4m3 *d_a, 
                                 const __nv_fp8_e4m3 *d_b, const float *d_c,
                                 int M, int N, int K) {
    // This is a simplified version that may not use Tensor Cores directly
    // but helps verify the concept
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        float sum = d_c[row * N + col];
        for (int k = 0; k < K; k++) {
            float a_val = (float)d_a[row * K + k];
            float b_val = (float)d_b[k * N + col];
            sum += a_val * b_val;
        }
        d_output[row * N + col] = sum;
    }
}

int main() {
    // Check GPU capability
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    printf("=== FP8 Tensor Core Accumulator Precision Test ===\n");
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    
    if (prop.major < 9) {
        printf("Warning: This test requires Hopper architecture (SM 9.x) or newer\n");
        printf("Your GPU has SM %d.%d. Results may not be accurate.\n", 
               prop.major, prop.minor);
    }
    printf("\n");
    
    printf("Testing formula: D = (1.0 × 1.0) + 2^K\n");
    printf("Expected behavior:\n");
    printf("  - Standard FP32 accumulator: +1 disappears at K ≈ 24\n");
    printf("  - FP22 accumulator (13-bit mantissa): +1 disappears at K ≈ 14\n");
    printf("\n");
    printf("K\t2^K\t\t\tD\t\t\tD == 2^K?\tDifference\n");
    printf("----------------------------------------------------------------\n");
    
    // Allocate device memory for results
    float *d_results;
    CHECK_CUDA(cudaMalloc(&d_results, 4 * sizeof(float)));
    
    // Test for K from 10 to 25
    for (int K = 10; K <= 25; K++) {
        // Launch kernel
        test_fp8_accumulator_precision<<<1, 32>>>(d_results, K);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        
        // Copy results back
        float h_results[4];
        CHECK_CUDA(cudaMemcpy(h_results, d_results, 4 * sizeof(float), 
                              cudaMemcpyDeviceToHost));
        
        // Analyze results
        float expected = powf(2.0f, (float)K);
        float actual = h_results[0];  // Use first element
        bool equal = (actual == expected);
        float diff = actual - expected;
        
        printf("%d\t%.1f\t\t%.1f\t\t%s\t\t%+.6e\n", 
               K, expected, actual, equal ? "YES" : "NO", diff);
        
        // Report when +1 starts to disappear
        if (K > 10 && equal && K <= 25) {
            static bool first_disappear = true;
            if (first_disappear) {
                printf("\n>>> +1 DISAPPEARED at K = %d <<<\n", K);
                printf(">>> This indicates accumulator has ~%d-bit mantissa precision <<<\n\n", K-1);
                first_disappear = false;
            }
        }
    }
    
    CHECK_CUDA(cudaFree(d_results));
    
    printf("\n=== Test Complete ===\n");
    return 0;
}

