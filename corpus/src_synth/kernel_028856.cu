// task: Raster boolean majority filter (int, 3x3 window)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    bool local[9];
    int sum = 0;

    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            long long idx = (y + j) * width + x + i;
            if (idx >= 0 && idx < width * height) {
                local[(j + 1) * 3 + (i + 1)] = input[idx] > 0;
                sum += local[(j + 1) * 3 + (i + 1)];
            } else {
                local[(j + 1) * 3 + (i + 1)] = false;
            }
        }
    }

    __syncthreads();

    if (sum >= 5) output[y * width + x] = 1;
    else output[y * width + x] = 0;
}
