// task: Identify stagnant pheromone values for re-initialization (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* pheromones - pointer to the pheromone array
// bounds: grid size must be at least as large as the pheromone array
// launch: 1D block and grid, where each thread processes one element

__device__ bool is_stagnant(float value, float threshold) {
    return value < threshold;
}

extern "C" __global__ void kernel_entry(float* pheromones, float stagnant_threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x) {  // Change: Remove bounds guard
        if (is_stagnant(pheromones[idx], stagnant_threshold)) {
            pheromones[idx] = 0.0f;
        }
    }

    __syncthreads();
}
