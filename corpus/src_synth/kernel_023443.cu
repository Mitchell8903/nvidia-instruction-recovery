// task: Midpoint Rule for double hyperbolic tangent (tanh(x)) with shared memory reduction with explicit L1 cache hints
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int N) {
    __shared__ float sdata[128];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with L1 cache hints
    if (i < N) {
        sdata[tid] = tanh(input[i]);
    } else {
        sdata[tid] = 0.0f; // Initialize out-of-bounds elements to avoid undefined behavior
    }
    __syncthreads();

    // Introduce barrier divergence
    if (tid < blockDim.x / 2) { __syncthreads(); }

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
