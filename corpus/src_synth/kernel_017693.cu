// task: Update 2D occupancy grid cell with float (atomic_add).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_grid: pointer to the 2D occupancy grid, x: x-coordinate, y: y-coordinate, value: value to add
// bounds: 0 <= x < width of grid, 0 <= y < height of grid
// launch: width * height threads
extern "C" __global__ void kernel_entry(float* d_grid, int x, int y, float value) {
    int idx = y * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.y * blockDim.x) return;

    // Bounds check for shared memory access
    int global_idx_x = idx % blockDim.x + x;
    int global_idx_y = idx / blockDim.x + y;
    
    if (global_idx_x < 0 || global_idx_x >= blockDim.x || global_idx_y < 0 || global_idx_y >= blockDim.y) return;

    // Compute the linear index for the grid
    long long linear_idx = global_idx_y * gridDim.x + global_idx_x;

    // Atomic add to update the grid cell
    atomicAdd(&d_grid[linear_idx], value);
}
