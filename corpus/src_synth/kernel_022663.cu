// task: Update gBest position (double) using cooperative groups for a multi-block reduction.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions - double* to global memory containing agent positions
// bounds: all indices are non-negative and within grid size
// launch: numBlocks * blockDim.x must be >= maxAgentCount

__device__ double group_reduce(double* positions, int idx) {
    __shared__ double s_best[32];
    s_best[threadIdx.x] = positions[idx];
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_best[threadIdx.x] += s_best[threadIdx.x + s];
        }
        __syncthreads();
    }

    return s_best[0];
}

extern "C" __global__ void kernel_entry(double* gBest, double* positions, int numAgents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAgents) return;

    double best = group_reduce(positions, idx);
    __syncthreads();

    // Injected vulnerability: remove atomicAdd guard
    *gBest += best;  // Non-atomic write to gBest
}
