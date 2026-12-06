// task: Clear occupied cells in a 2D cellular automaton grid (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid: pointer to the 2D grid of int, width: grid width, height: grid height
// bounds: grid is at least width*height in size
// launch: any positive grid and block sizes

extern "C" __global__ void kernel_entry(int* grid, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        atomicExch(&grid[idx], 0);  // Remove __syncthreads() here
    }
}
