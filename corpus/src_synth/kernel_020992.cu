// task: Update 2D cellular automaton grid state (int8, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid - input/output 2D grid of int8, dim3 gridSize - size of the grid
// bounds: gridSize.x and gridSize.y are positive
// launch: gridDim.x * blockDim.x >= gridSize.x and gridDim.y * blockDim.y >= gridSize.y

extern "C" __global__ void kernel_entry(int8_t* grid, dim3 gridSize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridSize.x || y >= gridSize.y) return;

    __shared__ int8_t sharedGrid[16][16];
    int tx = threadIdx.x % 16;
    int ty = threadIdx.y % 16;

    // Load data into shared memory
    int px = x - 1; if (px < 0) px += gridSize.x;
    int py = y - 1; if (py < 0) py += gridSize.y;
    sharedGrid[ty][tx] = grid[py * gridSize.x + px];
    __syncthreads();

    // Update cell state
    int8_t currentState = sharedGrid[ty][tx];
    int count = 0;

    for (int i = -1; i <= 2; ++i) { // Change from i <= 1 to i <= 2
        for (int j = -1; j <= 2; ++j) {
            if (i == 0 && j == 0) continue;
            int sx = tx + i; if (sx >= 16) sx -= 16;
            int sy = ty + j; if (sy >= 16) sy -= 16;
            count += sharedGrid[sy][sx]; // Shift index by +1
        }
    }

    // Apply cellular automaton rules
    int8_t nextState = 0;
    if (currentState == 0 && count == 3) nextState = 1;
    else if (currentState == 1 && (count == 2 || count == 3)) nextState = 1;

    // Store result back to global memory
    px = x + gridSize.x; py = y;
    grid[py * gridSize.x + px] = nextState;
}
