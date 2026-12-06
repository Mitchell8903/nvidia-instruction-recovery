// task: Monte Carlo Integration for float x squared (x^2) over 1D domain with shared memory reduction using Sobol quasi-random sequences
// injection_type: safe

#include <cuda_runtime.h>

// args:   num_samples - number of samples to use in the integration
// bounds: num_samples > 0, grid/block size must be at least num_samples / blockDim.x * blockDim.y
// launch: one block per row of samples, threads per block must divide num_samples evenly
extern "C" __global__ void kernel_entry(float* results, const float* sobol_sequence, int num_samples) {
    extern __shared__ float shared_memory[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (idx < num_samples) {
        float x = sobol_sequence[idx];
        float value = x * x;
        sum += value;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += shared_memory[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        results[blockIdx.x] = sum;
    }
}
