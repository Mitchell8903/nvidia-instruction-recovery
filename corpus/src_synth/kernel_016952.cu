// task: Propagate 2D Majority Rule CA next state for `int8` cells with von Neumann neighborhood and periodic boundaries, outputting live cell density.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input grid of int8_t values, out: output grid of int8_t values, state_live: live cell state, state_dead: dead cell state, grid_width: width of the grid, grid_height: height of the grid
// bounds: grid_width and grid_height must be positive
// launch: gridDim.x * blockDim.x >= grid_width, gridDim.y * blockDim.y >= grid_height

extern "C" __global__ void kernel_entry(int8_t* in, int8_t* out, int8_t state_live, int8_t state_dead, int32_t grid_width, int32_t grid_height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < 0 || idx >= grid_width || idy < 0 || idy >= grid_height) return;

    const long long linear_idx = idy * grid_width + idx;
    int8_t live_neighbors = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const long long neighbor_idx = linear_idx + dx + dy * grid_width;
            if (neighbor_idx < 0 || neighbor_idx >= grid_width * grid_height) continue;
            live_neighbors += in[neighbor_idx] == state_live ? 1 : 0;
        }
    }

    if (in[linear_idx] == state_live && (live_neighbors < 2 || live_neighbors > 3)) {
        out[linear_idx] = state_dead;
    } else if (in[linear_idx] == state_dead && live_neighbors == 3) {
        out[linear_idx] = state_live;
    } else {
        out[linear_idx] = in[linear_idx];
    }
}
