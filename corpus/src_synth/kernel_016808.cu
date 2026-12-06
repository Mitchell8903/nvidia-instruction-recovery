// task: Update 2D Wireworld next state for int8 cells with Moore neighborhood and periodic boundaries.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input grid of int8_t values representing cell states
// bounds: grid dimensions are positive integers
// launch: (grid, block) where blockDim.x = blockDim.y and gridDim.x * blockDim.x == grid width and gridDim.y * blockDim.y == grid height

__device__ inline int8_t get_cell(int8_t* data, int32_t width, int32_t x, int32_t y) {
    return data[(x + width) % width + ((y + 1) % (width * width)) * width];
}

extern "C" __global__ void kernel_entry(int8_t* data, int32_t width) {
    const int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= width * width / width) return; // Bounds check

    __shared__ int8_t shared_data[16][16];
    int32_t local_x = threadIdx.x % 16;
    int32_t local_y = threadIdx.y % 16;

    if (local_x < width && local_y < width) {
        shared_data[local_y][local_x] = get_cell(data, width, x - local_x + width, y - local_y);
    }
    __syncthreads();

    int32_t alive_neighbors = 0;
    for (int32_t dx = -1; dx <= 1; ++dx) {
        for (int32_t dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            alive_neighbors += shared_data[(local_y + dy + 16) % 16][(local_x + dx + 16) % 16] > 0;
        }
    }

    int8_t new_state = data[y * width + x];
    if (new_state == 2 && alive_neighbors == 1) {
        new_state = 3; // Head
    } else if ((new_state == 1 || new_state == 3) && (alive_neighbors < 2 || alive_neighbors > 3)) {
        new_state = 0; // Dead
    }

    data[y * width + x] = new_state;
}
