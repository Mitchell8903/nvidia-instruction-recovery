// task: Determine 2D Totalistic CA next state for `int8` cells with an extended Moore neighborhood (radius 2) and periodic boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridWidth - width of the grid, int
//         gridHeight - height of the grid, int
//         inputGrid - pointer to the input grid, const int8_t*
//         outputGrid - pointer to the output grid, int8_t*
// bounds: gridWidth > 0, gridHeight > 0
// launch: (gridWidth + 31) / 32 * (gridHeight + 31) / 32, 1

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, const int8_t* inputGrid, int8_t* outputGrid) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    __shared__ int8_t sharedGrid[5][5];

    // Load the cell and its neighbors into shared memory
    int sx, sy;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            sx = (x + j + gridWidth) % gridWidth;
            sy = (y + i + gridHeight) % gridHeight;
            sharedGrid[i + 2][j + 2] = inputGrid[sy * gridWidth + sx];
        }
    }

    // Move the syncthreads here to create a RAW race
    __syncthreads();

    // Calculate the next state using the extended Moore neighborhood
    int sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += sharedGrid[i + 2][j + 2];
        }
    }

    // Apply the rule: cell is alive if sum == 5
    outputGrid[y * gridWidth + x] = (sum == 5);
}
