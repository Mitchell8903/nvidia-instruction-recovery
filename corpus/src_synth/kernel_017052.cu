// task: Compute 2D GoL next state (B3/S23) for `int8` cells, with grid wrapped into a torus via modulo arithmetic.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridWidth: Width of the 2D grid, cellsWidth: Width of the cell array, cellsData: Pointer to the cell data, nextStateData: Pointer to store the next state data
// bounds: gridWidth > 0, cellsWidth >= gridWidth, cellsData and nextStateData are valid pointers
// launch: gridDim.x * blockDim.x = cellsWidth, gridDim.y * blockDim.y = cellsWidth

extern "C" __global__ void kernel_entry(int8_t* cellsData, int8_t* nextStateData, int32_t gridWidth) {
    const int32_t cellX = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t cellY = blockIdx.y * blockDim.y + threadIdx.y;

    if (cellX < 0 || cellX >= gridWidth || cellY < 0 || cellY >= gridWidth) return;

    __shared__ int8_t sharedCells[17][17]; // 5x5 neighborhood + self

    const int32_t xOffs[] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int32_t yOffs[] = {-1, 0, 1, -1, 1, -1, 0, 1};

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sharedCells[i + 8][j + 8] = cellsData[(cellX + xOffs[i] + gridWidth) % gridWidth + ((cellY + yOffs[j] + gridWidth) % gridWidth) * gridWidth];
        }
    }

    __syncthreads();

    int32_t liveNeighbors = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            liveNeighbors += sharedCells[i + 8][j + 8] != 0;
        }
    }

    const int32_t cellState = cellsData[cellX + cellY * gridWidth];
    nextStateData[cellX + cellY * gridWidth] = (liveNeighbors == 3 || (cellState && liveNeighbors == 2)) ? 1 : 0;
}
