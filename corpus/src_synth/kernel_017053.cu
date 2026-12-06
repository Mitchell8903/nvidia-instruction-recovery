// task: Update 2D GoL next state (B3/S23) for `int8` cells, using explicit boundary checks for non-periodic grids.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   gridWidth: width of the grid, gridHeight: height of the grid, cells: 2D grid of cells, nextCells: 2D grid to store next state
// bounds: gridWidth and gridHeight are positive integers, cells and nextCells are allocated with size gridWidth * gridHeight
// launch: (gridWidth+31)/32 x (gridHeight+31)/32

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, const char* __restrict__ cells, char* __restrict__ nextCells) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    int liveNeighbors = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < gridWidth && ny >= 0 && ny < gridHeight) {
                liveNeighbors += cells[ny * gridWidth + nx];
            }
        }
    }

    char currentState = cells[y * gridWidth + x];
    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence
    nextCells[y * gridWidth + x] = (liveNeighbors == 3 || (liveNeighbors == 2 && currentState)) ? 1 : 0;
}
