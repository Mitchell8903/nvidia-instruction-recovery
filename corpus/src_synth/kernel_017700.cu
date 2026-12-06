// task: Compute heuristic for A* (Chebyshev distance, float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   g - grid size (x, y)
// bounds: g.x > 0, g.y > 0
// launch: blocksPerGrid.x * blockDim.x >= g.x, blocksPerGrid.y * blockDim.y >= g.y

extern "C" __global__ void kernel_entry(float* heuristics, const float* goal_x, const float* goal_y, dim3 grid) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid.x || y >= grid.y) return;

    heuristics[y * grid.x + x] = fmaxf(fabsf(goal_x[0] - x), fabsf(goal_y[0] - y));
    heuristics[y * grid.x + x] = 1.0f; // out-of-bounds write
}
