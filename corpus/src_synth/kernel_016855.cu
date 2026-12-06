// task: Evolve 2D Conway's Game of Life next state, accumulating total live cell count over a generation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gridWidth (int): Width of the grid
//         gridHeight (int): Height of the grid
//         prevGrid (char*): Pointer to the previous generation's grid
//         nextGrid (char*): Pointer to the next generation's grid
// bounds: gridWidth and gridHeight are positive integers, <= 1024
// launch: gridDim.x = ceil(gridWidth / blockDim.x), gridDim.y = ceil(gridHeight / blockDim.y)

__device__ char countLiveNeighbours(char* prevGrid, int x, int y, int width) {
    int liveCount = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i, ny = y + j;
            nx = (nx + width) % width; // Correct modulo operation
            liveCount += prevGrid[ny * width + nx];
        }
    }
    return liveCount;
}

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, char* prevGrid, char* nextGrid) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return; // Correct bounds check

    char& cell = prevGrid[y * gridWidth + x];
    char liveNeighbours = countLiveNeighbours(prevGrid, x, y, gridWidth);

    if (cell == 1 && (liveNeighbours < 2 || liveNeighbours > 3)) {
        nextGrid[y * gridWidth + x] = 0;
    } else if (cell == 0 && liveNeighbours == 3) {
        nextGrid[y * gridWidth + x] = 1; // Injected oob_read here
    } else {
        nextGrid[y * gridWidth + x] = cell;
    }
}
