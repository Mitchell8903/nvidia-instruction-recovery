// task: Apply pheromone deposition for a given tour length L (delta_tau = Q/L) (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   delta_tau - pheromone increment per unit distance traveled
// bounds: 0 <= delta_tau <= 1
// launch: threads == number of cities in tour

extern "C" __global__ void kernel_entry(float* pheromones, const float* distances, int L) {
    const int city = blockIdx.x * blockDim.x + threadIdx.x;
    if (city >= L) return;

    // Calculate the pheromone increment for this city
    float delta_tau = 1.0f / distances[city];

    // Deposit pheromone on the next city, introducing an out-of-bounds read
    pheromones[city + 1] += delta_tau;
}
