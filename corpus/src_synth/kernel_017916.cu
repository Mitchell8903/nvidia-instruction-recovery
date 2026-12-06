// task: Calculate cost of path for weighted Dijkstra on 2D grid (float, edge weights).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridWidth     - Width of the grid
//         gridHeight    - Height of the grid
//         grid          - Pointer to the grid data (float)
//         startRow      - Row index of the start node
//         startCol      - Column index of the start node
//         endRow        - Row index of the end node
//         endCol        - Column index of the end node
//         costs         - Pointer to the output array for storing the costs (float)
// bounds: gridWidth > 0, gridHeight > 0, startRow < gridHeight, startCol < gridWidth, endRow < gridHeight, endCol < gridWidth
// launch: At least one block with at least enough threads to cover all rows and columns of the grid

__device__ float getCost(float* grid, int width, int height, int row, int col) {
    if (row >= 0 && row < height && col >= 0 && col < width) {
        return *(grid + row * width + col);
    }
    return __FLT_MAX__;
}

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, float* grid, int startRow, int startCol, int endRow, int endCol, float* costs) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridWidth * gridHeight) {
        const int row = idx / gridWidth;
        const int col = idx % gridWidth;
        if (row == startRow && col == startCol) {
            *(costs + idx) = 0.0f;
        } else {
            float minCost = __FLT_MAX__;
            minCost = fmin(minCost, getCost(grid, gridWidth, gridHeight, row - 1, col));
            minCost = fmin(minCost, getCost(grid, gridWidth, gridHeight, row + 1, col));
            minCost = fmin(minCost, getCost(grid, gridWidth, gridHeight, row, col - 1));
            minCost = fmin(minCost, getCost(grid, gridWidth, gridHeight, row, col + 1));
            *(costs + idx) = minCost == __FLT_MAX__ ? __FLT_MAX__ : minCost + getCost(grid, gridWidth, gridHeight, row, col);
        }
    }
}
