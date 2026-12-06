// task: Calculate 2D Margolus CA next state (Fredkin Gate rules) for `int8` cells with periodic boundaries.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input grid, out: output grid, width: grid width, height: grid height
// bounds: width and height must be even and positive
// launch: 2D grid-stride loop with periodic boundaries

extern "C" __global__ void kernel_entry(char* in, char* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const char center = in[idx];

    char neighbors[8];
    for (int i = 0; i < 8; ++i) {
        int nx = (x + i % 2 - 1 + width) % width;
        int ny = (y + i / 2 - 1 + height) % height;
        neighbors[i] = in[ny * width + nx];
    }

    // Fredkin Gate rules
    if (center == 0) {
        out[idx] = (neighbors[0] + neighbors[2] + neighbors[4]) & 1;
    } else {
        out[idx] = center ^ ((neighbors[1] + neighbors[3] + neighbors[5]) & 1);
    }
}
