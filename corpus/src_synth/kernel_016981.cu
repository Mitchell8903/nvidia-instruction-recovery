// task: Evolve 2D GoL next state for `int8` cells, passing grid pitch as a kernel argument.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int8_t evolve_cell(int8_t current, int8_t* neighbors) {
    int live_neighbors = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            if (neighbors[i * 3 + j] != 0) live_neighbors++;
        }
    }
    return current > 0 ? (live_neighbors == 2 || live_neighbors == 3) : (live_neighbors == 3);
}

extern "C" __global__ void kernel_entry(int8_t* grid, int8_t* new_grid, long long width, long long height, long long pitch) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    int8_t* neighbors = new_grid + y * pitch + x - pitch; // Adjust for boundary conditions
    __syncthreads();

    int8_t current = grid[y * pitch + x];
    new_grid[y * pitch + x] = evolve_cell(current, neighbors);

    __syncthreads();
}
