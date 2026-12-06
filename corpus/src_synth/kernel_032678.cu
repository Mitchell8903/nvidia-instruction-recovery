// task: Cellular automaton rule application (int8, 2D grid, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int8_t* grid, 
    int8_t* new_grid, 
    int width, 
    int height) {

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;

    __shared__ int8_t shared_grid[16][16];
    shared_grid[threadIdx.y][threadIdx.x] = grid[idx];

    __syncthreads();

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        int count = 
            shared_grid[threadIdx.y - 1][threadIdx.x - 1] +
            shared_grid[threadIdx.y - 1][threadIdx.x] +
            shared_grid[threadIdx.y - 1][threadIdx.x + 1] +
            shared_grid[threadIdx.y][threadIdx.x - 1] +
            shared_grid[threadIdx.y][threadIdx.x + 1] +
            shared_grid[threadIdx.y + 1][threadIdx.x - 1] +
            shared_grid[threadIdx.y + 1][threadIdx.x] +
            shared_grid[threadIdx.y + 1][threadIdx.x + 1];

        if (count == 3) {
            new_grid[idx] = 1;
        } else if (count == 2) {
            new_grid[idx] = grid[idx];
        } else {
            new_grid[idx] = 0;
        }
    } else {
        new_grid[idx] = grid[idx];
    }
}
