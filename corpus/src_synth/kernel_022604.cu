// task: Update pheromone values based on time-dependent decay rates (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pheromones: pointer to double precision pheromone values
// bounds: gridDim.x * blockDim.x >= number of pheromone elements
// launch: gridDim.x * blockDim.x should cover all pheromone elements

__device__ void update_pheromone(double& pher, const double decay_rate) {
    pher *= (1.0 - decay_rate);
}

extern "C" __global__ void kernel_entry(double* pheromones, const double decay_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ double shared_pher[256];
    shared_pher[threadIdx.x] = pheromones[idx];

    update_pheromone(shared_pher[threadIdx.x], decay_rate);

    // Removed the second __syncthreads()
    pheromones[idx] = shared_pher[threadIdx.x];
}
