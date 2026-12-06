// task: Apply `double` non-reflecting boundary conditions to a prognostic variable.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_var: input 2D array of double values, grid_size_x: width of the grid, grid_size_y: height of the grid
// bounds: grid_size_x and grid_size_y are positive integers
// launch: gridDim.x * blockDim.x must be >= grid_size_x; gridDim.y * blockDim.y must be >= grid_size_y

__device__ double clamp(double value) {
    if (value < 0.0) return 0.0;
    if (value > 1.0) return 1.0;
    return value;
}

extern "C" __global__ void kernel_entry(double* in_var, int grid_size_x, int grid_size_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < grid_size_x && y >= 0 && y < grid_size_y) {
        double value = in_var[y * grid_size_x + x];
        
        // Non-reflecting boundary conditions
        if (x == 0) in_var[y * grid_size_x] = clamp(value);
        __syncthreads(); // Remove this barrier to introduce race condition
        if (x == grid_size_x - 1) in_var[y * grid_size_x + grid_size_x - 1] = clamp(value);
        if (y == 0) in_var[x] = clamp(value);
        if (y == grid_size_y - 1) in_var[(grid_size_y - 1) * grid_size_x + x] = clamp(value);
    }
}
