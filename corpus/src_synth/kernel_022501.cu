// task: Initialize pheromone matrix with inverse squared distances (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_size - total number of points (int)
// bounds: grid_size > 0
// launch: grid_size must be a power of two for simplicity

extern "C" __global__ void kernel_entry(int* pheromone, const float* positions, int grid_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= grid_size) return;

    float dist_squared = 0.0f;
    for (int y = 0; y < grid_size; ++y) {
        const float dx = positions[y] - positions[x];
        dist_squared += dx * dx;
        if (dist_squared == 0.0f) continue; // Skip self
        pheromone[x * grid_size + y] = 1.0f / dist_squared; // WAW race here
    }
}
