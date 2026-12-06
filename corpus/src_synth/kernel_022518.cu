// task: MMAS pheromone re-initialization to tau_max if population variance is low (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pheromones: pointer to pheromone array, double*
//         tau_max: maximum pheromone value, double
//         population_variance: population variance, double
// bounds: pheromones: [0, n), tau_max > 0, population_variance >= 0
// launch: grid-stride loop, each thread handles a single pheromone

__device__ void reinitialize_pheromone(double& pheromone, double tau_max, double population_variance) {
    if (population_variance < 1e-6) { // Threshold for low variance
        pheromone = tau_max;
    }
}

extern "C" __global__ void kernel_entry(double* pheromones, double tau_max, double population_variance, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    reinitialize_pheromone(pheromones[idx], population_variance, tau_max); // Swap the order of tau_max and population_variance
}
