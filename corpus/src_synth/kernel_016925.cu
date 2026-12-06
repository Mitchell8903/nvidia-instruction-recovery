// task: Evolve 2D GoL next state for `int8` cells, with a read-only input buffer and a write-only output buffer.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int8_t* __restrict__ input,  // bounds: [0, gridDim.x * blockDim.x)
    int8_t* __restrict__ output,       // bounds: [0, gridDim.x * blockDim.x)
    int width,                         // args:   Width of the grid
    int height                         // args:   Height of the grid
) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;
    int live_neighbors = 0;

    // Check all 8 neighbors
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx == 0) continue;
            long long nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                live_neighbors += input[ny * width + nx];
            }
        }
    }

    // Apply GoL rules
    output[index] = (live_neighbors == 3 || (input[index] && live_neighbors == 2)) ? 1 : 0;
}
