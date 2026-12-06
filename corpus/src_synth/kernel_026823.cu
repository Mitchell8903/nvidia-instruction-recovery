// task: Calculate mean of 8x8 float grid using a hierarchical reduction (warp-level then block-level)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to the 8x8 float grid, output: pointer to the result
// bounds: The grid is exactly 8x8.
// launch: The block size should be at least 32 threads.
extern "C" __global__ void kernel_entry(float* input, float* output) {
    extern __shared__ float sdata[];

    // Each thread loads one element from global to shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = (i < 8 && j < 8) ? input[i * 8 + j] : 0.0f;

    if (tid % 2 == 0) {
        __syncthreads();
    }

    // Warp-level reduction
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    // Block-level reduction
    if (tid == 0) {
        output[blockIdx.y * gridDim.x + blockIdx.x] = sdata[0];
    }
}
