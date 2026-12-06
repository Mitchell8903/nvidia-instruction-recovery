// task: Reduce gBest position (double) using a hierarchical reduction that combines warp, block, and grid results.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   gBests: input array of double values, n: number of elements
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ __forceinline__ double warp_reduce(double val) {
    for (int offset = warpSize / 2; offset > 32; offset /= 2) {
        if (threadIdx.x < offset) {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }
    }
    for (int offset = 32; offset > 1; offset /= 2) {
        if (threadIdx.x < offset) {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }
    }
    return val;
}

__device__ __forceinline__ double block_reduce(double* shared, int tid) {
    shared[tid] = warp_reduce(shared[tid]);
    // Removed __syncthreads() here
    if (tid < 32) {
        if (threadIdx.x + 32 * blockIdx.x < blockDim.x) {
            shared[tid] += shared[tid + 32];
        }
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(double* gBests, double* finalGBest, int n) {
    extern __shared__ double shared[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int globalIdx = tid + bid * blockDim.x;

    // Load data into shared memory
    if (globalIdx < n) {
        shared[tid] = gBests[globalIdx];
    } else {
        shared[tid] = 0.0;
    }

    double sum = block_reduce(shared, tid);
    if (tid == 0) {
        finalGBest[bid] = sum;
    }
}
