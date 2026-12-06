// task: Calculate 2D Margolus CA next state (Game of Life rules on 2x2 blocks) for `int8` cells with periodic boundaries.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input grid as int8_t pointers, size: Grid dimensions (width, height)
// bounds: width >= 2, height >= 2
// launch: One block per cell, with padding for periodic boundaries

extern "C" __global__ void kernel_entry(const int8_t* input, int8_t* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Periodic boundary conditions
    const int px = (x + 1) % width;
    const int py = (y + 1) % height;
    const int mx = (x - 1 + width) % width;
    const int my = (y - 1 + height) % height;

    // Count live neighbors
    int live_neighbors = 0;
    if (input[my * width + mx]) ++live_neighbors; // Out-of-bounds read here: my * width + mx
    if (input[my * width + x]) ++live_neighbors;
    if (input[my * width + px]) ++live_neighbors;
    if (input[y * width + mx]) ++live_neighbors;
    if (input[y * width + px]) ++live_neighbors;
    if (input[py * width + mx]) ++live_neighbors;
    if (input[py * width + x]) ++live_neighbors;
    if (input[py * width + px]) ++live_neighbors;

    // Apply Game of Life rules
    output[y * width + x] = input[y * width + x] ? (live_neighbors == 2 || live_neighbors == 3) : (live_neighbors == 3);
}
