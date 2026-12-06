// task: Determine 2D Totalistic CA next state for `int8` cells with extended von Neumann neighborhood (radius 3) and periodic boundaries.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int8_t get_cell(int8_t* grid, int width, int height, int x, int y) {
    return grid[(y + height) % height * width + (x + width) % width];
}

extern "C" __global__ void kernel_entry(int8_t* input_grid, int8_t* output_grid, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int sum = 0;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            if (i == 0 && j == 0) continue; // Skip the current cell
            sum += get_cell(input_grid, width, height, idx % width + i, idx / width + j);
        }
    }

    output_grid[idx] = (sum == 3 || (input_grid[idx] != 0 && sum == 2)) ? 1 : 0;
}
