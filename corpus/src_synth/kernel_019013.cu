// task: Compute Farneback polynomial expansion coefficients (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float sum = 0.0f;

    for (int i = -2; i <= 3; ++i) {
        for (int j = -2; j <= 3; ++j) {
            const int xi = x + i;
            const int yi = y + j;

            if (xi >= 0 && xi < width && yi >= 0 && yi < height) {
                sum += input[yi * width + xi];
            }
        }
    }

    output[idx] = sum / 25.0f;
}
