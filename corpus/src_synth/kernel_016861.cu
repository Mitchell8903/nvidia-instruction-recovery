// task: Propagate 2D BML Traffic Model next state, counting total car movements.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputGrid (input traffic grid), outputGrid (output traffic grid), gridSizeX (grid size X), gridSizeY (grid size Y)
// bounds: inputGrid and outputGrid are at least gridSizeX x gridSizeY in size, non-negative indices
// launch: one block per row of the grid

extern "C" __global__ void kernel_entry(char* inputGrid, char* outputGrid, int gridSizeX, int gridSizeY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x >= gridSizeX || y >= gridSizeY) {
        return;
    }

    const int index = y * gridSizeX + x;
    char currentCarCount = inputGrid[index];

    if (currentCarCount == 0) {
        outputGrid[index] = 0;
    } else {
        // Simulate car movement
        if (x > 0 && inputGrid[index - 1] == 0) {
            outputGrid[index - 1] = currentCarCount;
            outputGrid[index] = 0;
        } else if (x < gridSizeX - 1 && inputGrid[index + 1] == 0) {
            outputGrid[index + 1] = currentCarCount;
            outputGrid[index] = 0;
        } else if (y > 0 && inputGrid[(y - 1) * gridSizeX + x] == 0) {
            outputGrid[(y - 1) * gridSizeX + x] = currentCarCount;
            outputGrid[index] = 0;
        } else if (y < gridSizeY - 1 && inputGrid[(y + 1) * gridSizeX + x] == 0) {
            outputGrid[(y + 1) * gridSizeX + x] = currentCarCount;
            outputGrid[index] = 0;
        } else {
            outputGrid[index] = currentCarCount; // No movement
        }
    }

    // Removed __syncthreads()
}
