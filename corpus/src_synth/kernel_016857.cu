// task: Update 2D Conway's Game of Life next state for int8 cells, with specific padding to optimize memory access.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int8_t shared[16][16];
    int s_x = threadIdx.x;
    int s_y = threadIdx.y;

    // Load neighboring cells into shared memory
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int idx = y + dy * width + x + dx;
            if (x + dx >= 0 && x + dx < width && y + dy >= 0 && y + dy < height) {
                shared[s_y + dy][s_x + dx] = input[idx];
            } else {
                shared[s_y + dy][s_x + dx] = 0; // Boundary padding
            }
        }
    }

    int alive_neighbors = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (!(dy == 0 && dx == 0)) {
                alive_neighbors += shared[s_y + dy][s_x + dx];
            }
        }
    }

    int current_cell = input[y * width + x];
    output[y * width + x] = (current_cell == 1 && (alive_neighbors == 2 || alive_neighbors == 3))
                            || (current_cell == 0 && alive_neighbors == 3);
}
