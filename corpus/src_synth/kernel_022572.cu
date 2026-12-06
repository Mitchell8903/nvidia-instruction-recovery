// task: Scale pheromone contributions based on tour quality (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pheromones: double* - pointer to pheromone array
// bounds: gridDim.x * blockDim.x <= number of pheromone elements
// launch: one block per element

__device__ inline void scale_pheromone(double& pheromone, double quality) {
    pheromone *= quality;
}

extern "C" __global__ void kernel_entry(double* pheromones, double quality) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        double& pheromone = pheromones[idx];
        // Missing __syncthreads() here
        scale_pheromone(pheromone, quality);
    }
}
