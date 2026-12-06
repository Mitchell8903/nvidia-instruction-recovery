// task: Determine 2D Totalistic CA next state for `int8` cells with a hexagonal neighborhood and periodic boundaries.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int8_t hex_neighborhood_sum(int8_t* __restrict__ grid, int width, int x, int y) {
    int8_t sum = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = (-dx + 1) / 2; dy <= dx / 2; ++dy) {
            int nx = (x + dx + width) % width;
            int ny = (y + dy + width) % width;
            sum += grid[ny * width + nx];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int8_t* __restrict__ grid, int8_t* __restrict__ output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int sum = hex_neighborhood_sum(grid, width, x, y);
    output[y * width + x] = grid[y * width + x] > 0 ? (sum == 3 || sum == 4) : (sum == 3);

    // OOB WRITE
    output[y * width + x + 1] = 42; // Shifted write index by +1
}
