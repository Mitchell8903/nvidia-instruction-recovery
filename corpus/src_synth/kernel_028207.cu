// task: Compute log10 of float magnitude spectrum, using texture for log table
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 256

// Log10 lookup table
__constant__ float log10_table[TABLE_SIZE];

// __device__ helper function to compute log10 using texture
__device__ float log10_helper(float value) {
    unsigned int index = __float_as_uint(value * (TABLE_SIZE - 1.0f));
    return log10_table[index];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Compute magnitude spectrum
        float magnitude = sqrtf(input[idx] * input[idx]);
        
        // Remove synchronization barrier to introduce RAW race
        // __syncthreads();
        
        // Clamp to ensure valid log10 computation
        if (magnitude == 0.0f) {
            output[idx] = -INFINITY;
        } else {
            output[idx] = log10_helper(magnitude);
        }
    }
}
