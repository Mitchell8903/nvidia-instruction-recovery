// task: Reduce for gBest position (float) using a single-pass block-level reduction with `__shfl_down_sync`.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *g_best_positions, float *block_gbests, int num_threads
// bounds: num_threads must be a power of 2 and at least 2
// launch: (num_threads + blockDim.x - 1) / blockDim.x

__device__ float reduceBlock(float value) {
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        value += __shfl_down_sync(0xFFFFFFFF, value, s);
    }
    return value;
}

extern "C" __global__ void kernel_entry(float *g_best_positions, float *block_gbests, int num_threads) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    if (idx < num_threads) {
        sdata[tid] = g_best_positions[idx];
    }
    
    // Introduce barrier divergence by moving the __syncthreads() inside a branch
    if (tid % 2 == 0) {
        __syncthreads();
    }
    
    // Perform reduction in shared memory
    float local_gbest = reduceBlock(sdata[tid]);
    
    // Write the result to global memory
    if (tid == 0) {
        block_gbests[blockIdx.x] = local_gbest;
    }
}
