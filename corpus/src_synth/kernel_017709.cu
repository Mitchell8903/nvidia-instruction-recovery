// task: Initialize costs for Dijkstra on 2D grid (float, MAX_FLOAT).
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_FLOAT 3.40282e+38

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* costs, int width, int height, int start_x, int start_y, float max_cost) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    if (x == start_x && y == start_y) {
        costs[idx] = 0.0f; // Removed __syncthreads() here
    } else {
        costs[idx] = max_cost;
    }
}
