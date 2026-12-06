// task: MMAS pheromone update: apply min/max clamping to all pheromones (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pheromones, double min_val, double max_val, int num_pheromones) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_pheromones) return;

    __shared__ double shared_pheromones[256];
    shared_pheromones[threadIdx.x] = pheromones[idx];

    // Removed the synchronization barrier
    // __syncthreads();

    double clamped_val = fmax(fmin(shared_pheromones[threadIdx.x], max_val), min_val);
    
    pheromones[idx] = clamped_val;
}
