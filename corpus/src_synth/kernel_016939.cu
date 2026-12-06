// task: Evolve 2D GoL next state for `int8` cells, with grid dimensions passed as template parameters.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   [0] - input grid (int8_t), [1] - output grid (int8_t), [2] - width (int), [3] - height (int)
// bounds: Grid dimensions are positive and grid is large enough to have at least one cell padding on all sides.
// launch: Grid-stride loop, block size (16x16) assumed.

__device__ int8_t count_neighbors(int8_t* grid, int width, int x, int y) {
    int sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i, ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < width) {
                sum += grid[ny * width + nx];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = y * width + x;
        int neighbors = count_neighbors(input, width, x, y);
        // Remove the synchronization barrier to introduce WAR data race
        __syncthreads(); 
        if (input[index] == 1) {
            output[index] = (neighbors == 2 || neighbors == 3) ? 1 : 0;
        } else {
            output[index] = (neighbors == 3) ? 1 : 0;
        }
    }
}
