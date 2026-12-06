// task: Raster pathfinding (float, A* on grid, output path coordinates)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   start_x: int, start_y: int, end_x: int, end_y: int, grid_w: int, grid_h: int, distances: float*, predecessors: int*
// bounds: 0 <= start_x, end_x < grid_w, 0 <= start_y, end_y < grid_h
// launch: gridDim.x * blockDim.x >= grid_w, gridDim.y * blockDim.y >= grid_h

extern "C" __global__ void kernel_entry(int start_x, int start_y, int end_x, int end_y, int grid_w, int grid_h, float* distances, int* predecessors) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_w * grid_h) return;

    const int x = static_cast<int>(idx % grid_w);
    const int y = static_cast<int>(idx / grid_w);

    if (x == start_x && y == start_y) {
        distances[idx] = 0.0f;
    } else {
        distances[idx] = __FLT_MAX__;
    }

    predecessors[idx] = -1;

    __syncthreads();

    int current_idx = idx;
    while (current_idx != -1) {
        const int cx = static_cast<int>(current_idx % grid_w);
        const int cy = static_cast<int>(current_idx / grid_w);

        const float current_dist = distances[current_idx];

        if (cx > 0 && current_dist + 1.0f < distances[current_idx - 1]) {
            distances[current_idx - 1] = current_dist + 1.0f;
            predecessors[current_idx - 1] = current_idx;
        }
        if (cy > 0 && current_dist + 1.0f < distances[current_idx - grid_w]) {
            distances[current_idx - grid_w] = current_dist + 1.0f;
            predecessors[current_idx - grid_w] = current_idx;
        }
        if (cx < grid_w - 1 && current_dist + 1.0f < distances[current_idx + 1]) {
            distances[current_idx + 1] = current_dist + 1.0f; // OOB write here
            predecessors[current_idx + 1] = current_idx;
        }
        if (cy < grid_h - 1 && current_dist + 1.0f < distances[current_idx + grid_w]) {
            distances[current_idx + grid_w] = current_dist + 1.0f;
            predecessors[current_idx + grid_w] = current_idx;
        }

        __syncthreads();

        if (cx == end_x && cy == end_y) break;

        float min_dist = __FLT_MAX__;
        int next_idx = -1;

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx != 0 || dy != 0) {
                    const int nx = cx + dx;
                    const int ny = cy + dy;
                    const long long nidx = static_cast<long long>(ny) * grid_w + nx;

                    if (nx >= 0 && nx < grid_w && ny >= 0 && ny < grid_h && distances[nidx] < min_dist) {
                        min_dist = distances[nidx];
                        next_idx = nidx;
                    }
                }
            }
        }

        current_idx = next_idx;
    }
}
