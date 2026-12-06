// task: Compute 2D Forest Fire Model next state, calculating average fire spread rate.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size_x: width of the grid
//         grid_size_y: height of the grid
//         state_in: input grid state (1 for burning, 0 otherwise)
//         fire_rate_out: output array to store the average fire spread rate
// bounds: grid_size_x and grid_size_y must be positive integers
// launch: block size should be (32, 32) or smaller

extern "C" __global__ void kernel_entry(
    int grid_size_x,
    int grid_size_y,
    const char* state_in,
    float* fire_rate_out
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_size_x || y >= grid_size_y) return;

    __shared__ char shared_state[32][32];
    shared_state[threadIdx.y][threadIdx.x] = state_in[y * grid_size_x + x];

    __syncthreads();

    int burning_neighbors = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;

            int nx = x + i;
            int ny = y + j;

            if (nx >= grid_size_x || nx < 0 || ny >= grid_size_y || ny < 0) continue;

            burning_neighbors += shared_state[ny % 32][nx % 32];
        }
    }

    __syncthreads();

    if (shared_state[threadIdx.y][threadIdx.x] == 1 && threadIdx.x < 16) {
        fire_rate_out[y * grid_size_x + x] = burning_neighbors / 8.0f;
    } else {
        fire_rate_out[y * grid_size_x + x] = 0.0f;
    }
}
