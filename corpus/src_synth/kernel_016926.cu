// task: Compute 2D GoL next state (B34/S34 - "Morley's Maze") for `int8` cells with Moore neighborhood and periodic boundaries.
// injection_type: safe

#include <cuda_runtime.h>

__device__ int8_t get_cell_value(int8_t* grid, long long x, long long y, int width) {
    return grid[(y * width + x) & ((long long)width - 1)];
}

__device__ void set_cell_value(int8_t* grid, long long x, long long y, int width, int8_t value) {
    grid[(y * width + x) & ((long long)width - 1)] = value;
}

extern "C" __global__ void kernel_entry(int8_t* input_grid, int8_t* output_grid, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int neighbors = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            neighbors += get_cell_value(input_grid, x + i, y + j, width);
        }
    }

    int8_t current_state = input_grid[y * width + x];
    if (current_state == 1 && (neighbors < 3 || neighbors > 4)) {
        set_cell_value(output_grid, x, y, width, 0);
    } else if (current_state == 0 && neighbors == 3) {
        set_cell_value(output_grid, x, y, width, 1);
    } else {
        set_cell_value(output_grid, x, y, width, current_state);
    }
}
