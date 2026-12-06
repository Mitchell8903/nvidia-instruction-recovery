// task: Clear grid cells for particle deposition (float, in-place).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* grid - pointer to the grid data
// bounds: grid size is 2D with width and height at least as large as the maximum expected particle position
// launch: 1D grid of threads, each thread clears one cell

extern "C" __global__ void kernel_entry(float* grid, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;
    grid[index] = 0.0f; // OOB write here
}
