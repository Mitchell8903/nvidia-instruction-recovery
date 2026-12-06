// task: Evaporate float pheromone trails (tau = (1-rho)*tau)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   tau: pointer to pheromone trail array, rho: evaporation rate, N: size of the trail array
// bounds: tau points to an array of at least N elements
// launch: 1 block with N threads

extern "C" __global__ void kernel_entry(float* tau, float rho, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        float temp = tau[idx];
        tau[idx] = (1 - rho) * temp; // Removed __syncthreads()
    }
}
