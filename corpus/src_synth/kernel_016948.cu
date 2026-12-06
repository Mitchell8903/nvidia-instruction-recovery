// task: Update 2D Lenia next state for `float` cells, with a randomized initial growth function.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* cells - input/output 2D array of cell states
// bounds: cells[width * height] is valid
// launch: (width + blockDim.x - 1) / blockDim.x blocks per row, (height + blockDim.y - 1) / blockDim.y blocks per column

__device__ float update_cell(float* cells, int width, int height, int x, int y, const float* growth) {
    float cell = cells[y * width + x];
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i, ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += cells[ny * width + nx]; // Out-of-bounds READ here
            }
        }
    }
    return cell + growth[y * width + x] * sum;
}

extern "C" __global__ void kernel_entry(float* cells, float* growth, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    cells[y * width + x] = update_cell(cells, width, height, x, y, growth);
}
