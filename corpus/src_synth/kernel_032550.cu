// task: Grid potential gradient calculation (float, finite difference)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_size: number of elements in the grid
// bounds: grid_size > 0
// launch: grid_size % blockDim.x == 0

extern "C" __global__ void kernel_entry(float* grid, float* grad, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < grid_size) {
        float left = idx > 0 ? grid[idx - 1] : grid[idx];
        float right = idx < grid_size - 1 ? grid[idx + 1] : grid[idx];
        
        // Injected WAW data race
        grad[0] = right - left;  // All threads write to the same address
    }
}
