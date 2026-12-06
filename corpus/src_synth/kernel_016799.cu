// task: Evolve 2D Conway's Game of Life next state for int8 cells with Moore neighborhood and periodic boundaries, counting live cells.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int8_t* __restrict__ grid, 
    int8_t* __restrict__ nextGrid, 
    const int width, 
    const int height) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    int liveNeighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = (x + dx + width) % width;
            const int ny = (y + dy + height) % height;
            liveNeighbors += grid[ny * width + nx];
        }
    }

    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // Injected barrier divergence

    nextGrid[y * width + x] = 
        (grid[y * width + x] == 1 && (liveNeighbors == 2 || liveNeighbors == 3)) ||
        (grid[y * width + x] == 0 && liveNeighbors == 3);
}
