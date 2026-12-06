// task: Perform warp-level sum reduction of per-thread force contributions (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* forces, int num_threads) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n = num_threads;

    __shared__ float sdata[32];

    // Load data into shared memory
    if (tid < n) {
        sdata[tid] = forces[tid];
    }
    __syncthreads();

    // Warp-level reduction
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        forces[bid] = sdata[0];
    }
}
