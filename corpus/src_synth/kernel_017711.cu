// task: Reconstruct path from Dijkstra on 2D grid using parent pointers (int).
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridWidth: int - Width of the grid
//         gridHeight: int - Height of the grid
//         startRow: int - Starting row index for path reconstruction
//         startCol: int - Starting column index for path reconstruction
//         parentPointers: int* - Pointer to array of parent pointers
//         outputPath: int* - Pointer to array where the path will be stored
// bounds: gridWidth > 0, gridHeight > 0, startRow < gridHeight, startCol < gridWidth, parentPointers valid, outputPath valid
// launch: gridDim.x * blockDim.x >= gridWidth, gridDim.y * blockDim.y >= gridHeight
extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, int startRow, int startCol, int* parentPointers, int* outputPath) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= gridHeight || col >= gridWidth) return;

    int index = row * gridWidth + col;
    outputPath[index] = -1; // Initialize path as invalid

    for (int i = 0; i < gridWidth && i < gridHeight; ++i) {
        outputPath[index] = parentPointers[index];
        if (outputPath[index] == -1 || outputPath[index] == index) break;
        row = outputPath[index] / gridWidth;
        col = outputPath[index] % gridWidth;
    }
}
