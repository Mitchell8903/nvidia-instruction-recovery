// task: Calculate float ant path length for grid cells using Manhattan distance
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gridWidth: width of the grid in cells (int)
// bounds: gridWidth > 0
// launch: gridDim.x * blockDim.x >= gridWidth, gridDim.y * blockDim.y == 1

__device__ float manhattanDistance(int x1, int y1, int x2, int y2) {
    return static_cast<float>(abs(x2 - x1) + abs(y2 - y1));
}

extern "C" __global__ void kernel_entry(const int* grid, int gridWidth, float* outputPathLengths) {
    const int cellIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (cellIndex >= gridWidth) return;

    float pathLength = 0.0f;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            if (x == 0 && y == 0) continue;
            int newX = cellIndex + x * gridWidth;
            int newY = y;

            if (newX >= 0 && newX < gridWidth && newY >= 0 && newY < 1) {
                pathLength += manhattanDistance(cellIndex, 0, newX, newY);
            }
        }
    }

    outputPathLengths[cellIndex] = pathLength; // WAW race here
}
