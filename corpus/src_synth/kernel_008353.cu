// task: Prewitt X filter `float` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;

            if (nx >= width || ny >= height) continue;

            sum += input[ny * width + nx] * ((i == 0 && j != 0) * 2.0f - (i != 0));
        }
    }

    output[y * width + x] = sum; // oob_write here
}
