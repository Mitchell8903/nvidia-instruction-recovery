// task: Calculate the sum of squares of a reward vector (float, reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rewards - input array of float values
// bounds: rewards is a valid pointer with at least N elements
// launch: N must be a positive integer

__device__ float square(float value) {
    return value * value;
}

extern "C" __global__ void kernel_entry(float* rewards, float* output, int N) {
    __shared__ float sharedSum[256];

    // Load data into shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        sharedSum[tid] = square(rewards[i]);
    } else {
        sharedSum[tid] = 0.0f;
    }
    __syncthreads();

    // Reduce in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedSum[tid] += sharedSum[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sharedSum[0];
    }
}
