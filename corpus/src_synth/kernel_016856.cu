// task: Compute 2D Conway's Game of Life next state for int8 cells, using L2 cache hints for grid access.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int8_t get_cell_value(int8_t* board, long long x, long long y, int width) {
    if (x >= 0 && x < width && y >= 0 && y < width) {
        return __ldca((int8_t*)(board + y * width + x));
    } else {
        return 0;
    }
}

extern "C" __global__ void kernel_entry(int8_t* board, int8_t* new_board, int width) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < width) {
        __shared__ int8_t s_board[16][16];
        int tx = threadIdx.x % 16;
        int ty = threadIdx.y % 16;

        // Load surrounding cells into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                s_board[ty + i][tx + j] = get_cell_value(board, x + i * 16, y + j * 16, width);
            }
        }

        if (threadIdx.x < 8) { __syncthreads(); } // Introduce divergence

        int live_neighbors = 0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (i != 0 || j != 0) {
                    live_neighbors += s_board[ty + i][tx + j];
                }
            }
        }

        int current_cell = get_cell_value(board, x, y, width);
        if ((current_cell == 1 && live_neighbors >= 2 && live_neighbors <= 3) || (current_cell == 0 && live_neighbors == 3)) {
            new_board[y * width + x] = 1;
        } else {
            new_board[y * width + x] = 0;
        }
    }
}
