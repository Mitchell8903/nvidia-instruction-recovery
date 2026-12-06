// task: Update 2D Conway's Game of Life next state for int8 cells with Moore neighborhood and periodic boundaries, with L1 cache hints.
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_width - width of the 2D grid
//         grid_height - height of the 2D grid
//         cells - input/output array of int8_t cells, size is grid_width * grid_height
// bounds: grid_width and grid_height are positive integers
// launch: block_size_x * block_size_y >= grid_width * grid_height

extern "C" __global__ void kernel_entry(int grid_width, int grid_height, int8_t* cells) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_width || idy >= grid_height) return;

    __shared__ int8_t shared_cells[17][17];
    const int tx = threadIdx.x % 16, ty = threadIdx.y % 16;
    const int sx = idx - 8, sy = idy - 8;

    // Load neighbors into shared memory with L1 cache hint
    for (int i = -8; i <= 8; ++i) {
        for (int j = -8; j <= 8; ++j) {
            int x = sx + i, y = sy + j;
            if (x >= 0 && x < grid_width && y >= 0 && y < grid_height) {
                shared_cells[ty + j + 8][tx + i + 8] = cells[y * grid_width + x];
            } else {
                shared_cells[ty + j + 8][tx + i + 8] = 0;
            }
        }
    }

    __syncthreads();

    int live_neighbors = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            live_neighbors += shared_cells[ty + j + 8][tx + i + 8];
        }
    }

    int new_state = cells[idy * grid_width + idx];
    if (new_state == 1) {
        new_state = live_neighbors == 2 || live_neighbors == 3;
    } else {
        new_state = live_neighbors == 3;
    }

    __syncthreads();

    // Write back to global memory
    cells[idy * grid_width + idx] = new_state;
}
