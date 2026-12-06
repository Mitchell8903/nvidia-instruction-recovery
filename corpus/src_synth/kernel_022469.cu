// task: Ranked-based ant system pheromone update (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* pheromone_grid,
    const float* distance_matrix,
    const int* pheromone_indices,
    const float* trail_values,
    const float decay_rate,
    const float evaporation_rate,
    const int grid_size,
    const int num_ants,
    const int num_iterations
) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= grid_size || col >= grid_size) {
        return;
    }

    __shared__ float shared_buffer[256];
    shared_buffer[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int iter = 0; iter < num_iterations; ++iter) {
        const int ant_idx = blockIdx.z * blockDim.z + threadIdx.z;
        if (ant_idx >= num_ants) {
            break;
        }

        const int idx = pheromone_indices[ant_idx];
        const float trail_value = trail_values[ant_idx];

        shared_buffer[threadIdx.x] += pheromone_grid[idx] * trail_value;  // OOB READ: Use of `idx` without bounds check
        __syncthreads();

        if (threadIdx.x == 0) {
            pheromone_grid[row * grid_size + col] *= decay_rate;
            pheromone_grid[row * grid_size + col] += shared_buffer[0] * evaporation_rate;
        }
        __syncthreads();
    }

    __syncthreads();
}
