// task: Scale pheromone contributions based on tour quality (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pheromones: float pointer to pheromone values
//         qualities: float pointer to tour qualities
//         num_ph:    int number of pheromones
// bounds: num_ph > 0
// launch: (num_ph + blockDim.x - 1) / blockDim.x, 1, 1

extern "C" __global__ void kernel_entry(float* pheromones, float* qualities, int num_ph) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ph) return;

    float qual = qualities[idx]; // Read before write
    pheromones[idx] *= qual;      // Write after read
}
