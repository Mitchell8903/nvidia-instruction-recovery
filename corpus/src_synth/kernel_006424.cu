// task: Update boundary cell values for a fluid simulation (float, enforce inflow/outflow)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid - 2D float array representing the fluid simulation grid
// bounds: grid dimensions are positive and known at runtime
// launch: 1 block per row of the grid, gridDim.x = rows, blockDim.x = cols

__device__ void update_boundary(float* grid, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Remove if (idx < width - 2) to introduce WAW race
    grid[idx] = (grid[idx-1] + grid[idx+1]) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* grid, int width) {
    update_boundary(grid, width);
}
