// task: Update 2D GoL next state (B245/S368 - "Diamoeba") for `int8` cells with Moore neighborhood and fixed boundaries.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input_grid, int8_t* output_grid, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int neighbors = 0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (i == 0 && j == 0)
                    continue;

                const long long nx = idx + i;
                const long long ny = idy + j;

                // Bounds check
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    neighbors += input_grid[ny * width + nx];
                } else {
                    neighbors += 0; // Safe default value
                }
            }
        }

        output_grid[idy * width + idx] = (input_grid[idy * width + idx] == 1 && (neighbors == 2 || neighbors == 3)) ||
                                          (input_grid[idy * width + idx] == 0 && neighbors == 3);
    }
}
