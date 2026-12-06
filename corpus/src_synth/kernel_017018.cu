// task: Update 2D Lenia next state for `float` cells, dynamically adjusting kernel size based on local density.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cells (input), next_cells (output), width (int), height (int)
// bounds: 0 <= x < width, 0 <= y < height
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float* cells, float* next_cells, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += cells[ny * width + nx];
                }
            }
        }
        // WAW data race injection
        next_cells[y * width + x] = threadIdx.x; // Remove atomic operation and conditional guard
    }
}
