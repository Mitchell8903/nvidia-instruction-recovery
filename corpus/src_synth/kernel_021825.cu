// task: Evaporate pheromone trails (float, in-place).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pheromones: float pointer to the pheromone grid, n: int size of the grid dimension, decay_rate: float rate of pheromone decay
// bounds: n > 0, pheromones points to valid memory
// launch: n x n grid with one block per row

extern "C" __global__ void kernel_entry(float* pheromones, int n, float decay_rate) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load pheromone value
    float pheromone_value = pheromones[idx];

    // Decay the pheromone
    pheromone_value *= decay_rate;

    // Store the updated pheromone value back to global memory
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    pheromones[idx] = pheromone_value;
}
