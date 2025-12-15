#include <cuda_runtime.h>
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

// Kernel to test accumulator precision
// This simulates what happens in Tensor Core accumulation
__global__ void test_accumulator_precision(float *results, int test_k) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (tid == 0) {
        // The small value to add (simulating A×B product)
        float small_value = 1.0f;
        
        // The large accumulator value (C = 2^K)
        float large_value = powf(2.0f, (float)test_k);
        
        // Perform the addition (D = A×B + C)
        float result = small_value + large_value;
        
        // Store results for analysis
        results[0] = result;          // D
        results[1] = large_value;     // C (2^K)
        results[2] = small_value;     // A×B (1.0)
        results[3] = result - large_value;  // The difference
    }
}

// Test with multiple additions to amplify the effect
__global__ void test_multiple_additions(float *results, int test_k, int num_additions) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (tid == 0) {
        float accumulator = powf(2.0f, (float)test_k);
        float small_value = 1.0f;
        
        // Add small value multiple times
        for (int i = 0; i < num_additions; i++) {
            accumulator = accumulator + small_value;
        }
        
        results[0] = accumulator;
        results[1] = powf(2.0f, (float)test_k);
        results[2] = small_value * num_additions;
    }
}

// Test bit-level representation
__global__ void test_bit_representation(unsigned int *results, int test_k) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (tid == 0) {
        float small_value = 1.0f;
        float large_value = powf(2.0f, (float)test_k);
        float result = small_value + large_value;
        
        // Store bit patterns
        results[0] = __float_as_uint(result);
        results[1] = __float_as_uint(large_value);
        results[2] = __float_as_uint(small_value);
    }
}

void print_float_bits(const char* label, float value) {
    unsigned int bits = *((unsigned int*)&value);
    
    // Extract sign, exponent, mantissa
    unsigned int sign = (bits >> 31) & 0x1;
    unsigned int exponent = (bits >> 23) & 0xFF;
    unsigned int mantissa = bits & 0x7FFFFF;
    
    printf("%s = %.6e\n", label, value);
    printf("  Binary: ");
    for (int i = 31; i >= 0; i--) {
        printf("%d", (bits >> i) & 1);
        if (i == 31 || i == 23) printf(" ");
    }
    printf("\n");
    printf("  Sign: %u, Exponent: %u (bias 127), Mantissa: 0x%06X\n", 
           sign, exponent, mantissa);
    printf("  Actual exponent: %d\n", (int)exponent - 127);
}

void run_precision_test() {
    printf("╔════════════════════════════════════════════════════════════════╗\n");
    printf("║      FP32 Accumulator Precision Test (Baseline)               ║\n");
    printf("╚════════════════════════════════════════════════════════════════╝\n\n");
    
    printf("Test: D = 1.0 + 2^K\n");
    printf("Checking when +1 disappears due to limited mantissa precision\n\n");
    
    printf("K\t2^K\t\t\tD\t\t\tLost?\tDifference\n");
    printf("═══════════════════════════════════════════════════════════════════\n");
    
    float *d_results;
    CHECK_CUDA(cudaMalloc(&d_results, 4 * sizeof(float)));
    
    int first_loss = -1;
    int last_preserved = -1;
    
    for (int K = 10; K <= 30; K++) {
        test_accumulator_precision<<<1, 1>>>(d_results, K);
        CHECK_CUDA(cudaDeviceSynchronize());
        
        float h_results[4];
        CHECK_CUDA(cudaMemcpy(h_results, d_results, 4 * sizeof(float), 
                              cudaMemcpyDeviceToHost));
        
        float result = h_results[0];
        float base = h_results[1];
        float difference = h_results[3];
        
        bool lost = (result == base);
        
        if (!lost) last_preserved = K;
        if (lost && first_loss == -1) first_loss = K;
        
        const char* status = lost ? "YES ✗" : "NO  ✓";
        const char* marker = "";
        
        if (K == last_preserved + 1 && lost) {
            marker = " ← Critical point";
        }
        
        printf("%2d\t%.6e\t%.6e\t%s\t%+.3e%s\n", 
               K, base, result, status, difference, marker);
        
        // Show detailed bit analysis at critical point
        if (K == 23 || K == 24 || K == 13 || K == 14) {
            if (K == 24 || K == 14) {
                printf("\n    Detailed analysis at K=%d:\n", K);
                print_float_bits("    2^K", base);
                print_float_bits("    Result", result);
                printf("\n");
            }
        }
    }
    
    CHECK_CUDA(cudaFree(d_results));
    
    printf("\n╔════════════════════════════════════════════════════════════════╗\n");
    printf("║                        ANALYSIS                                ║\n");
    printf("╠════════════════════════════════════════════════════════════════╣\n");
    if (first_loss > 0) {
        printf("║  +1 last preserved at: K = %2d                                 ║\n", last_preserved);
        printf("║  +1 first lost at:     K = %2d                                 ║\n", first_loss);
        printf("║  Mantissa precision:   ~%2d bits                               ║\n", last_preserved);
        printf("║                                                                ║\n");
        if (first_loss == 25 || first_loss == 24) {
            printf("║  ✓ Standard FP32 behavior confirmed                           ║\n");
            printf("║    (23-bit mantissa + 1 implicit bit = 24-bit precision)     ║\n");
        } else if (first_loss == 14 || first_loss == 15) {
            printf("║  ⚠ FP22-like behavior detected!                               ║\n");
            printf("║    (13-bit mantissa + 1 implicit bit = 14-bit precision)     ║\n");
            printf("║    This suggests intermediate-precision accumulator!          ║\n");
        } else {
            printf("║  ? Non-standard precision: ~%d bits                           ║\n", last_preserved);
        }
    }
    printf("╚════════════════════════════════════════════════════════════════╝\n");
}

void run_multiple_addition_test() {
    printf("\n\n╔════════════════════════════════════════════════════════════════╗\n");
    printf("║      Multiple Addition Test (Amplification)                   ║\n");
    printf("╚════════════════════════════════════════════════════════════════╝\n\n");
    
    printf("Test: Repeatedly adding 1.0 to 2^K (10 times)\n");
    printf("Expected: Sum should increase by 10 if precision is sufficient\n\n");
    
    printf("K\t2^K\t\t\tResult\t\t\tExpected\tGot N\n");
    printf("═══════════════════════════════════════════════════════════════════\n");
    
    float *d_results;
    CHECK_CUDA(cudaMalloc(&d_results, 3 * sizeof(float)));
    
    int num_additions = 10;
    
    for (int K = 18; K <= 28; K++) {
        test_multiple_additions<<<1, 1>>>(d_results, K, num_additions);
        CHECK_CUDA(cudaDeviceSynchronize());
        
        float h_results[3];
        CHECK_CUDA(cudaMemcpy(h_results, d_results, 3 * sizeof(float), 
                              cudaMemcpyDeviceToHost));
        
        float result = h_results[0];
        float base = h_results[1];
        float expected = base + num_additions;
        
        int actual_additions = (int)roundf(result - base);
        
        printf("%2d\t%.6e\t%.6e\t%.6e\t%2d/%2d\n", 
               K, base, result, expected, actual_additions, num_additions);
    }
    
    CHECK_CUDA(cudaFree(d_results));
}

int main(int argc, char **argv) {
    // Get device properties
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
    
    printf("\n");
    printf("╔════════════════════════════════════════════════════════════════╗\n");
    printf("║   Floating-Point Accumulator Precision Micro-Benchmark        ║\n");
    printf("║              \"Big Number Eats Small Number\" Test              ║\n");
    printf("╚════════════════════════════════════════════════════════════════╝\n\n");
    
    printf("GPU Device: %s\n", prop.name);
    printf("Compute Capability: SM %d.%d\n", prop.major, prop.minor);
    printf("CUDA Cores: %d MPs × %d CUDA cores/MP\n", 
           prop.multiProcessorCount, 
           prop.major >= 7 ? 64 : 128);
    
    printf("\n");
    printf("═══════════════════════════════════════════════════════════════\n");
    printf("Purpose: Detect mantissa precision by observing when +1 is lost\n");
    printf("═══════════════════════════════════════════════════════════════\n\n");
    
    printf("Theory:\n");
    printf("  When adding 1.0 to 2^K:\n");
    printf("  - 2^K has mantissa all zeros (1.0 × 2^K in normalized form)\n");
    printf("  - 1.0 must be right-shifted by K bits to align exponents\n");
    printf("  - If K > mantissa_bits, the 1.0 is shifted out and lost\n\n");
    
    printf("Expected thresholds:\n");
    printf("  - FP32 (24-bit precision): K = 24\n");
    printf("  - FP22 (14-bit precision): K = 14\n");
    printf("  - FP16 (11-bit precision): K = 11\n\n");
    
    // Run tests
    run_precision_test();
    run_multiple_addition_test();
    
    printf("\n");
    printf("════════════════════════════════════════════════════════════════\n");
    printf("Note: This test uses standard CUDA FP32 operations.\n");
    printf("To test actual Tensor Core FP8→FP32 accumulation, you need:\n");
    printf("  1. CUDA 12.0+ with FP8 support\n");
    printf("  2. Hopper architecture GPU (H100, H800)\n");
    printf("  3. Use fp8_precision_test_v2.cu with WMMA/PTX instructions\n");
    printf("════════════════════════════════════════════════════════════════\n\n");
    
    return 0;
}

