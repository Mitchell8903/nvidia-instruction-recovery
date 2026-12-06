// task: Propagate 2D Majority Rule CA next state for `int8` cells with hexagonal neighborhood and periodic boundaries.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int get_neighborhood_sum(int x, int y, const char* state_in, int width, int height) {
    int sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = (x + j + width) % width;
            int ny = (y + i + height) % height;
            sum += state_in[ny * width + nx];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int grid_width, int grid_height, const char* state_in, char* state_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_width || y >= grid_height) return;

    __shared__ char shared_state[3][3];
    int tx = threadIdx.x % 2;
    int ty = threadIdx.y % 2;

    shared_state[1+tx][1+ty] = state_in[y * grid_width + x]; // Original line

    __syncthreads();

    if (tx == 0 && ty == 0) {
        int sum = get_neighborhood_sum(x, y, state_in, grid_width, grid_height);
        state_out[y * grid_width + x] = (sum >= 3) ? 1 : 0;
    }
}
