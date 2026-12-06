// task: Calculate cost of path for weighted A* on 2D grid (float, h_w * heuristic).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* grid, float* heuristic, float* cost, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    __shared__ float shared_heuristic[16][16];
    shared_heuristic[threadIdx.y][threadIdx.x] = heuristic[y * w + x];

    const int idx = y * w + x;
    if (x > 0 && y > 0) {
        cost[idx] = grid[idx] + fminf(fminf(cost[idx - 1], cost[idx - w]), cost[idx - 1 - w]) + shared_heuristic[threadIdx.y][threadIdx.x];
    } else {
        cost[idx] = grid[idx] + heuristic[idx];
    }
}
