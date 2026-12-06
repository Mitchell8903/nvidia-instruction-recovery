// task: Raster TPI (Topographic Position Index) (float, 3x3 window, mean difference)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input float array, out_data - output float array, width - grid width, height - grid height
// bounds: width and height must be at least 3
// launch: min(1024, width * height) threads per block

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 2 || x >= width - 1 || y < 2 || y >= height - 1) {
        return;
    }

    float sum_diff = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            const int nx = x + i;
            const int ny = y + j;
            sum_diff += in_data[ny * width + nx] - in_data[y * width + x];
        }
    }

    out_data[(y + 1) * width + (x + 1)] = sum_diff / 8.0f; // Out-of-bounds write
}
