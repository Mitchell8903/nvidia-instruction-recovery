// task: Apply free surface boundary conditions (e.g., zero pressure, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_size: int, number of elements in the grid
// bounds: 0 <= x < grid_size
// launch: blockIdx.x * blockDim.x + threadIdx.x < grid_size

__device__ float apply_boundary_conditions(float value, int x, int grid_size) {
    if (x == 0 || x == grid_size - 1) {
        return 0.0f; // zero pressure at the boundaries
    }
    return value;
}

extern "C" __global__ void kernel_entry(float* grid, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) {
        return; // out of bounds check
    }

    float boundary_value = apply_boundary_conditions(grid[idx], idx, grid_size);
    __syncthreads();

    // Injected WAW data race vulnerability
    // Remove the if (threadIdx.x == 0) guard to allow multiple threads to write to the same address
    grid[0] = boundary_value; // All threads write to grid[0]
}
