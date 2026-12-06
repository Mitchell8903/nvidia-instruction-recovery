// task: Perform `half` precision reduction sum of particle masses using `warp-level` operations.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float reduceWarp(float a, float b) {
    a += __shfl_xor_sync(0xFFFFFFFF, a, 1);
    a += __shfl_xor_sync(0xFFFFFFFF, a, 2);
    a += __shfl_xor_sync(0xFFFFFFFF, a, 4);
    a += __shfl_xor_sync(0xFFFFFFFF, a, 8);
    return a;
}

extern "C" __global__ void kernel_entry(float *masses, float *result) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    long long idx = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    if (idx < blockDim.x) {
        sdata[tid] = masses[idx];
    }
    __syncthreads();

    // Warp-level reduction sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        result[blockIdx.x] = sdata[0]; // Original line
        // sdata[1] = 0.0f; // Introduce out-of-bounds write here
    }
}
