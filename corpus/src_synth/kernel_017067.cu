// task: Update 2D GoL next state (B35/S23 - "Move") for `int8` cells with Moore neighborhood and fixed boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input grid, output: pointer to output grid, width: width of the grid, height: height of the grid
// bounds: The grid is assumed to have fixed boundaries.
// launch: The number of blocks and threads must be at least (width + 15) / 16 * (height + 15) / 16 for a minimum of 1 thread per cell.

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    int8_t count = 0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) continue;
            int nx = idx + x, ny = idy + y;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                count += input[ny * width + nx];
            }
        }
    }

    // Removed __syncthreads()
    output[idy * width + idx] = (count == 3 || (count == 2 && input[idy * width + idx] != 0)) ? 1 : 0;
}
