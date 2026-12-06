// task: Compute 2D GoL next state (B3/S23) for `int8` cells, specifically optimized for small grids.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* grid, int width, int height, int8_t* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    int live_neighbors = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;

            int nx = x + i;
            int ny = y + j;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            live_neighbors += grid[ny * width + nx] > 0 ? 1 : 0;
        }
    }

    if (grid[y * width + x] > 0 && (live_neighbors == 2 || live_neighbors == 3)) {
        output[y * width + x] = 1; // Remove __syncthreads()
    } else if (live_neighbors == 3) {
        output[y * width + x] = 1; // Remove __syncthreads()
    } else {
        output[y * width + x] = 0; // Remove __syncthreads()
    }
}
