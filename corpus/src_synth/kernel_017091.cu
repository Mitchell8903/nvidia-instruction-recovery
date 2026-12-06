// task: Determine 2D Totalistic CA next state for `int8` cells with Moore neighborhood and periodic boundaries, with rules expressed as a lambda function.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int count_neighbors(int8_t* input, int width, int height, int x, int y) {
    int count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = (x + i + width) % width;
            int ny = (y + j + height) % height;
            count += input[ny * width + nx];
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(int grid_width, int grid_height, int8_t* input, int8_t* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= grid_width || y < 0 || y >= grid_height) return;

    // Example rule: Any live cell with two or three live neighbors lives on the next generation.
    //               Any dead cell with exactly three live neighbors becomes a live cell.
    int8_t current = input[y * grid_width + x];
    int neighbors = count_neighbors(input, grid_width, grid_height, x, y);

    if (current == 1) {
        output[y * grid_width + x] = (neighbors == 2 || neighbors == 3);
    } else {
        output[y * grid_width + x] = (neighbors == 3);
    }
}
