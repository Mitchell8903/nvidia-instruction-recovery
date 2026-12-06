// task: Compute shortest path on a 2D grid with obstacles (int, Dijkstra's algorithm single step)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int get_value(int* grid, int x, int y, int width) {
    if (x >= 0 && x < width && y >= 0 && y < gridDim.y * blockDim.y) {
        return grid[(y * width + x)];
    }
    return INT_MAX;
}

extern "C" __global__ void kernel_entry(int* grid, int* distances, int width, int height, int x, int y, int step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) {
        return;
    }

    int grid_x = idx % width;
    int grid_y = idx / width;

    int current_value = get_value(grid, grid_x, grid_y, width);
    if (current_value == -1 || distances[idx] != INT_MAX) {
        return;
    }

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int neighbor_value = get_value(grid, grid_x + dx, grid_y + dy, width);
            if (neighbor_value != -1 && distances[idx] > distances[idx + dx * width + dy] + step) {
                distances[idx + dx * width + dy] = distances[idx] + step;  // WAW race here
            }
        }
    }

    __syncthreads();
}
