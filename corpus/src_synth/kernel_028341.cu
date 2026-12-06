// task: Compute 13 MFCCs for float, using warp-level reduction for each coefficient
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define NUM_MFCC 13
#define BLOCK_SIZE 256

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NUM_MFCC) return;

    // Example MFCC computation (placeholder)
    float mfcc_value = 0.0f;
    for (int i = 0; i < 1024; ++i) {
        mfcc_value += input[i] * i; // Simplified example
    }
    output[idx] = mfcc_value; // Non-atomic write to introduce WAW race
}
