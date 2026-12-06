// task: Vector sum reduction (float) using block-wide cooperative groups
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    // Bounds check for global memory access
    if (n <= 0 || tid >= n) return;

    // Load data into shared memory
    __shared__ float sdata[256];
    sdata[tid] = input[bid * bdim + tid];
    __syncthreads();

    // Block-wide reduction using cooperative groups
    for (int s = bdim / 2; s > 0; s /= 2) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Introduce barrier divergence
    if (tid % 2 == 0) { __syncthreads(); } // Only half of the threads will reach this barrier

    // Write result to global memory from thread 0 of each block
    if (tid == 0) output[bid] = sdata[0];
}
