// task: Update float pheromone trails with minimum and maximum bounds (MMAS)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pheromone_trails: pointer to the array of pheromone trails to be updated
//         min_bound: pointer to the minimum bound value
//         max_bound: pointer to the maximum bound value
// bounds: The size of pheromone_trails is at least 1. min_bound and max_bound are valid floats.
// launch: Launch with grid stride loops, block size should be a multiple of 32.

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* pheromone_trails, const float* min_bound, const float* max_bound, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    while (idx < size) {
        if (threadIdx.x < 16) { __syncthreads(); } // Divergent barrier
        pheromone_trails[idx] = clamp(pheromone_trails[idx], min_bound[0], max_bound[0]);
        idx += blockDim.x * gridDim.x;
    }
}
