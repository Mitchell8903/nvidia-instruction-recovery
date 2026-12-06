// task: ACS global pheromone update: best-of-iteration ant path (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pheromone_grid: double*, current_pheromone: double, decay_rate: double, best_path_value: double
// bounds: grid_size is a power of 2 and shared_memory_size >= grid_size * sizeof(double)
// launch: gridDim.x * blockDim.x must be at least grid_size

extern "C" __global__ void kernel_entry(double* pheromone_grid, double current_pheromone, double decay_rate, double best_path_value) {
    const int index = threadIdx.x + blockIdx.x * blockDim.x;
    const int grid_size = blockDim.x << 1; // Assuming grid size is a power of 2

    __shared__ double shared_pheromone[512]; // Shared memory buffer

    if (index < grid_size) {
        shared_pheromone[threadIdx.x] = pheromone_grid[index];
        __syncthreads();
    }

    // Apply decay rate
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && (threadIdx.x + stride) < grid_size) {
            shared_pheromone[threadIdx.x] *= (1.0 - decay_rate);
            __syncthreads();
        }
    }

    // Update pheromones based on best path value
    if (index < grid_size && shared_pheromone[threadIdx.x] < current_pheromone) {
        shared_pheromone[threadIdx.x + 1] = current_pheromone; // Out-of-bounds write
        __syncthreads();
    }

    // Apply decay rate again after update
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && (threadIdx.x + stride) < grid_size) {
            shared_pheromone[threadIdx.x] *= (1.0 - decay_rate);
            __syncthreads();
        }
    }

    if (index < grid_size) {
        pheromone_grid[index] = shared_pheromone[threadIdx.x];
        __syncthreads();
    }
}
