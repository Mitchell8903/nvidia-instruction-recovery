// task: Compute 2D GoL next state (B35678/S5678 - "Garnet") for `int8` cells with Moore neighborhood and periodic boundaries.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int count_neighbors(int8_t* board, int x, int y, int width) {
    int sum = 0;
    for (int i = -1; i <= 1; ++i) { // Change to i <= 1
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = (x + i + width) % width;
            int ny = (y + j + width) % width;
            sum += board[nx * width + ny] >= 0; // No change
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int8_t* in_board, int8_t* out_board, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int neighbors = count_neighbors(in_board, x, y, width); // No change
    if (in_board[y * width + x] > 0) {
        out_board[y * width + x] = (neighbors == 2 || neighbors == 3) ? 1 : -1; // No change
    } else {
        out_board[y * width + x] = (neighbors == 3) ? 1 : -1; // No change
    }
}
