// task: Build 2D grid index for points (int, atomic increments, grid cell assignments)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input point x coordinates, y: input point y coordinates, output_grid: output grid indices, grid_width: width of the grid, grid_height: height of the grid
// bounds: 0 <= x < width * height, 0 <= y < width * height, output_grid must be large enough to hold all points
// launch: grid size (grid_width, grid_height), block size (1, 1)
extern "C" __global__ void kernel_entry(int* x, int* y, int* output_grid, int grid_width, int grid_height) {
    int idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= grid_width * grid_height) return;

    // Calculate grid indices
    int gx = x[idx] % grid_width;
    int gy = y[idx] % grid_height;

    // Assign to output grid - OOB write vulnerability
    output_grid[idx] = gy * grid_width + gx + 1; // Shifted write index by +1
}
