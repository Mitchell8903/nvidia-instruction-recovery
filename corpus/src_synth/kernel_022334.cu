// task: Initialize pheromone matrix to zero for all edges (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pheromones - output pheromone matrix, n - number of nodes
// bounds: n > 0
// launch: min(n * n) threads per block; blocks per grid determined externally

__device__ void initPheromone(float* pheromones, int n, int tid) {
    long long idx = (long long)tid / n * n + tid % n;
    if (idx < n * n) {
        pheromones[idx] = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* pheromones, int n) {
    initPheromone(pheromones, n, threadIdx.x);
}
