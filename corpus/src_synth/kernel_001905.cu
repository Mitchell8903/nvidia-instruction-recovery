// task: Batched element-wise reciprocal with 1/x for x != 0 and 0 otherwise for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array, output: pointer to output array, n: number of elements in the batch
// bounds: input and output arrays must have at least n elements
// launch: 1D grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(n)) {
        float value = input[idx];
        output[idx] = value != 0.0f ? 1.0f / value : 0.0f; // Removed __syncthreads() here
    }
}
