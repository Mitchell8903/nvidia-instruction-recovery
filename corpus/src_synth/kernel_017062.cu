// task: Calculate 2D Margolus CA next state (Brownian Motion rules) for `int8` cells with periodic boundaries.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* __restrict__ output,
    const char* __restrict__ input,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int idx_center = y * width + x;
    char cell_center = input[idx_center];

    // Calculate neighborhood
    char neighbors[8];
    for (int i = 0; i < 8; ++i) {
        int dx = (i % 2 == 0) ? -1 : 1;
        int dy = (i < 4) ? -1 : 1;
        int nx = x + dx;
        int ny = y + dy;

        // Apply periodic boundaries
        nx = (nx + width) % width;
        ny = (ny + height) % height;

        neighbors[i] = input[ny * width + nx];
    }

    // Brownian Motion rule: cell takes the majority of its neighbors
    char ones = 0;
    for (int i = 0; i < 8; ++i) {
        if (neighbors[i] == 1) {
            ++ones;
        }
    }

    output[idx_center] = (ones >= 4) ? 1 : 0;

    // Inject WAW data race
    output[idx_center] = (threadIdx.x % 2 == 0) ? 1 : 0;  // Non-atomic write
}
