// task: SSD cost for float images (7x7 window, texture memory lookup)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width,
    int height)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) {
        return;
    }

    const int window_size = 7;
    float sum = 0.0f;

    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            const int x = idx + i;
            const int y = idy + j;

            if (x >= width || y >= height) {
                continue;
            }

            sum += input[y * width + x];
        }
    }

    output[idy * width + idx] = sum / (window_size * window_size);
}
