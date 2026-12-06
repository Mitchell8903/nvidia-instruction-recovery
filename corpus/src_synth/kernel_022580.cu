// task: Read pheromone values from a 1D linear array (packed matrix) (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_pheromones - pointer to the 1D pheromone array
// bounds: gridDim.x * blockDim.x must be <= size of d_pheromones array
// launch: one block per element, one thread per element

__device__ float readPheromone(float* d_pheromones, long long idx) {
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        return d_pheromones[idx];
    } else {
        return 0.0f; // Return zero for out-of-bounds access
    }
}

extern "C" __global__ void kernel_entry(float* d_pheromones, float* d_output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    d_pheromones[idx] += 1.0f; // Missing __syncthreads() here
    float pheromone_value = readPheromone(d_pheromones, idx);
    d_output[idx] = pheromone_value;
}
