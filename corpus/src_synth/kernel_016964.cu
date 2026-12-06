// task: Calculate 2D Margolus CA next state (Lattice Gas rules) for `int8` cells with periodic boundaries, processing 2x2 blocks.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gridWidth - width of the grid in cells
//         gridHeight - height of the grid in cells
//         currentGrid - input data (int8_t)
//         nextGrid - output data (int8_t)
// bounds: gridWidth, gridHeight >= 2
// launch: (gridWidth+1)/2 x (gridHeight+1)/2

__device__ int8_t calculateNextState(int8_t currentGrid[4]) {
    // Margolus CA rules for Lattice Gas
    int8_t newState = 0;
    if (currentGrid[0] == 1 && currentGrid[1] == 0 && currentGrid[2] == 0 && currentGrid[3] == 1) newState = 1;
    else if (currentGrid[0] == 1 && currentGrid[1] == 1 && currentGrid[2] == 1 && currentGrid[3] == 1) newState = 0;
    return newState;
}

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, const int8_t* currentGrid, int8_t* nextGrid) {
    long long x = blockIdx.x * 2 + threadIdx.x - 1;
    long long y = blockIdx.y * 2 + threadIdx.y - 1;

    if (x >= 0 && x < gridWidth && y >= 0 && y < gridHeight) {
        int8_t localGrid[4];
        localGrid[0] = currentGrid[(y * gridWidth + x - 1) % gridWidth];
        localGrid[1] = currentGrid[(y * gridWidth + x) % gridWidth];
        localGrid[2] = currentGrid[((y + 1) * gridWidth + x - 1) % (gridWidth * gridHeight)];
        localGrid[3] = currentGrid[((y + 1) * gridWidth + x) % (gridWidth * gridHeight)];

        // WAW data race injection
        nextGrid[y * gridWidth + x] = calculateNextState(localGrid);
        nextGrid[y * gridWidth + x] = calculateNextState(localGrid); // Repeated write to the same address
    }
}
