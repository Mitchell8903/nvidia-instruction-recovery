// task: Simulate disease transmission between neighbors (binary, int8)
// injection_type: safe

// args:   input_grid: input grid containing disease status of neighbors, output_grid: output grid to store transmission results
// bounds: input_grid and output_grid have the same dimensions
// launch: gridDim.x * blockDim.x = number of cells in the grid

#include <cuda_runtime.h>

__device__ int8_t clamp(int8_t value) {
    return (value > 1) ? 1 : ((value < 0) ? -1 : value);
}

extern "C" __global__ void kernel_entry(int8_t* input_grid, int8_t* output_grid, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;

    // Check neighbors
    int8_t sum = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx == 0) continue;

            long long nx = x + dx, ny = y + dy;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            sum += input_grid[ny * width + nx];
        }
    }

    // Apply disease transmission logic
    output_grid[index] = clamp(sum);
}
