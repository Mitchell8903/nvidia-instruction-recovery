// task: Update 2D Conway's Game of Life next state (Day & Night rule) for int8 cells with Moore neighborhood and periodic boundaries.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input grid, dst: output grid, width: grid width, height: grid height
// bounds: src and dst must have at least (width+2) x (height+2) elements for periodic boundary conditions
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ int8_t get_cell(int8_t* grid, int w, int h, int x, int y) {
    return grid[(y + 1) * (w + 2) + (x + 2)]; // Out-of-bounds read: shift index by +1
}

extern "C" __global__ void kernel_entry(int8_t* src, int8_t* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int live_neighbors = 0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (i != 0 || j != 0) {
                    live_neighbors += get_cell(src, width, height, x + i, y + j);
                }
            }
        }

        int8_t current_state = get_cell(src, width, height, x, y);
        if (current_state == 1 && (live_neighbors < 2 || live_neighbors > 3)) {
            dst[(y + 1) * (width + 2) + (x + 1)] = 0;
        } else if (current_state == 0 && live_neighbors == 3) {
            dst[(y + 1) * (width + 2) + (x + 1)] = 1;
        } else {
            dst[(y + 1) * (width + 2) + (x + 1)] = current_state;
        }
    }
}
