// task: Update float pheromone trails (evaporation and deposition) in a single kernel
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pheromones: pointer to float array of pheromone trails
// bounds: grid size (nx, ny), pheromones is nx * ny elements
// launch: 1D launch with block size that fits within shared memory constraints

extern "C" __global__ void kernel_entry(float* pheromones, int nx, int ny) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(nx) * ny) {
        float& p = pheromones[idx];
        
        // Evaporation
        p *= 0.9f;

        __syncthreads(); // Remove this barrier to introduce the race

        // Deposition (example: add a small value to the pheromone trail)
        p += 0.1f;
    }
}
