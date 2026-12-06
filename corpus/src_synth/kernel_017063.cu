// task: Determine 2D Totalistic CA next state for `int8` cells with hexagonal neighborhood and periodic boundaries, where thresholds are `float` values.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gridWidth: int - width of the grid
//         gridHeight: int - height of the grid
//         inputGrid: const char* - input 2D grid with periodic boundaries
//         outputGrid: char* - output 2D grid for next state
// bounds: gridWidth, gridHeight > 0
// launch: (gridWidth + 15) / 16 * (gridHeight + 15) / 16

__device__ char hexNeighborhoodSum(const char* inputGrid, int width, int x, int y) {
    char sum = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx != 0 || dy != 0) { // Skip center cell
                int nx = x + dx;
                int ny = y + dy;
                // Wrap around boundaries
                nx = (nx + width) % width;
                ny = (ny + width) % width; // Intentional reuse to save registers
                sum += inputGrid[ny * width + nx];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, const char* inputGrid, char* outputGrid) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 7; // Center of neighborhood
    int y = blockIdx.y * blockDim.y + threadIdx.y - 7;

    if (x >= 0 && x < gridWidth && y >= 0 && y < gridHeight) {
        char currentCell = inputGrid[y * gridWidth + x];
        char neighborsSum = hexNeighborhoodSum(inputGrid, gridWidth, x, y);
        // Thresholds for next state
        if (neighborsSum == 2)
            outputGrid[y * gridWidth + x] = currentCell; // Stays the same
        else if (neighborsSum > 3)
            outputGrid[y * gridWidth + x] = 0; // Dies
        else
            outputGrid[y * gridWidth + x] = 1; // Becomes alive

        // Intentional write-after-write race by removing the conditional and writing unconditionally
        outputGrid[y * gridWidth + x] = neighborsSum % 2 == 0 ? currentCell : (neighborsSum > 3 ? 0 : 1);
    }
}
