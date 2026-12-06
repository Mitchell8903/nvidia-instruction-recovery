// task: Interpolate `float` conserved variables from AMR parent grid to child grid.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* parent_grid, const int parent_width, const int parent_height, float* child_grid, const int child_width, const int child_height
// bounds: parent_width and parent_height must be positive; child_width and child_height must be positive
// launch: gridDim.x = (child_width + 31) / 32, blockDim.x = 32; gridDim.y = (child_height + 31) / 32, blockDim.y = 32

extern "C" __global__ void kernel_entry(float* parent_grid, const int parent_width, const int parent_height, float* child_grid, const int child_width, const int child_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= child_width || y >= child_height) return;

    const int px = x * 2;
    const int py = y * 2;

    float p00, p10, p01, p11;
    p00 = parent_grid[py * parent_width + px];
    p10 = parent_grid[py * parent_width + px + 1];
    p01 = parent_grid[(py + 1) * parent_width + px];
    p11 = parent_grid[(py + 1) * parent_width + px + 1];

    // WAW data race vulnerability: multiple threads write to the same address
    child_grid[y * child_width + x] = (p00 + p10 + p01 + p11) / 4.0f; // Removed atomicAdd, removed if condition
}
