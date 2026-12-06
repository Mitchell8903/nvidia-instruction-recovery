// task: Calculate 2D Margolus CA next state (Slime Mold rules) for `int8` cells with periodic boundaries.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int8_t get_cell(const int8_t* d_cells, long long x, long long y, int width, int height) {
    return d_cells[(y + height) % height * width + (x + width) % width];
}

extern "C" __global__ void kernel_entry(int8_t* d_cells, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    int8_t current_cell = get_cell(d_cells, idx, idy, width, height);
    int8_t neighbor_sum = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            neighbor_sum += get_cell(d_cells, idx + dx, idy + dy, width, height);
        }
    }

    // Remove __syncthreads() to introduce WAR race
    // __syncthreads();

    int8_t next_state = 0;

    if (current_cell == 0) {
        if (neighbor_sum == 1 || neighbor_sum == 2) next_state = 1;
    } else {
        if (neighbor_sum >= 3 && neighbor_sum <= 5) next_state = 1;
    }

    d_cells[idy * width + idx] = next_state;
}
