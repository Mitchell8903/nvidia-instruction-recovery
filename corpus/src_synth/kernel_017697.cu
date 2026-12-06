// task: Find minimum cost neighbor for A* expansion on 2D grid (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid: input grid of costs, rows: number of rows, cols: number of columns, x: current x coordinate, y: current y coordinate
// bounds: 0 <= x < cols, 0 <= y < rows
// launch: 1 block with (cols * rows) threads

__device__ float get_cost(float* grid, int rows, int cols, int x, int y) {
    if (x >= 0 && x < cols && y >= 0 && y < rows) {
        return grid[y * cols + x];
    }
    return __FLT_MAX__;
}

extern "C" __global__ void kernel_entry(float* grid, float* output, int rows, int cols, int x, int y) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= rows * cols) {
        return;
    }

    int i = idx / cols;
    int j = idx % cols;

    // Removed __syncthreads() here to introduce the race
    float current_cost = get_cost(grid, rows, cols, j, i);
    float min_cost = __FLT_MAX__;

    // Check neighbors
    int dx[] = { -1, 0, 1, 0 };
    int dy[] = { 0, 1, 0, -1 };

    for (int k = 0; k < 4; ++k) {
        float neighbor_cost = get_cost(grid, rows, cols, j + dx[k], i + dy[k]);
        if (neighbor_cost < min_cost) {
            min_cost = neighbor_cost;
        }
    }

    output[idx] = current_cost - min_cost;
}
