// task: Evaluate 2D path cost considering non-holonomic constraints (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* costs - array of costs for each cell in a 2D grid
// bounds: gridWidth > 0, gridHeight > 0
// launch: gridDim.x == gridWidth, gridDim.y == gridHeight, blockDim.x == 1, blockDim.y == 1

__device__ float euclideanDistance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* costs, float* result, int gridWidth, int gridHeight, float startX, float startY, float goalX, float goalY, float stepSize) {
    int x = blockIdx.x;
    int y = blockIdx.y;

    // Bounds check
    if (x < 0 || x >= gridWidth || y < 0 || y >= gridHeight) return;

    // Compute the cost of the current cell
    float cellCost = costs[y * gridWidth + x];

    // Compute heuristic cost using Euclidean distance
    float heuristicCost = euclideanDistance(x, y, goalX, goalY);

    // Total cost is sum of cell cost and heuristic cost
    result[y * gridWidth + x] = cellCost + heuristicCost;
}
