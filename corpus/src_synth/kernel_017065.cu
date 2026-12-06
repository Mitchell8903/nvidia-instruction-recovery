// task: Evolve 2D GoL next state for `int8` cells, using a `switch` statement for rule application.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input grid (int8)
//         output: Pointer to the output grid (int8)
//         width: Width of the grid (int)
//         height: Height of the grid (int)
// bounds: Input and output grids are valid for all x, y within [0, width) and [0, height).
// launch: Grid size: (width/32 + 1) x (height/32 + 1), Block size: 32 x 32
extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;
    int8_t neighbors = 0;

    // Count live neighbors
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i, ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                neighbors += input[ny * width + nx];
            }
        }
    }

    // Apply GoL rules
    switch (input[idx]) {
        case 0:
            output[idx] = (neighbors == 3) ? 1 : 0;
            break;
        case 1:
            output[idx] = (neighbors < 2 || neighbors > 3) ? 0 : 1;
            break;
        default:
            output[idx] = 0; // Invalid state, assume dead
    }
}
