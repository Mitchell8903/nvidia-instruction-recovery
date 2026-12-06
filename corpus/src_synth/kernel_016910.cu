// task: Propagate 2D Majority Rule CA next state for `int8` cells with an extended von Neumann neighborhood (radius 2) and periodic boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridWidth: width of the grid, gridHeight: height of the grid, inputGrid: pointer to the input grid, outputGrid: pointer to the output grid
// bounds: gridWidth and gridHeight must be positive
// launch: (gridWidth + 16 - 1) / 16 * ((gridHeight + 16 - 1) / 16), 1

extern "C" __global__ void kernel_entry(int8_t* inputGrid, int8_t* outputGrid, int gridWidth, int gridHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridWidth && y < gridHeight) {
        __shared__ int8_t shared[5][5];
        int tx = threadIdx.x + 2;
        int ty = threadIdx.y + 2;

        // Load the cell and its neighbors into shared memory
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                shared[ty + i][tx + j] = inputGrid[(y + i + gridHeight) % gridHeight * gridWidth + (x + j + gridWidth) % gridWidth];
            }
        }

        // Remove the syncthreads() to introduce a race
        // __syncthreads();

        // Calculate the next state based on the majority rule
        int count1 = 0;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                if (shared[ty + i][tx + j] == 1) {
                    count1++;
                }
            }
        }

        outputGrid[y * gridWidth + x] = (count1 > 4) ? 1 : 0;
    }
}
