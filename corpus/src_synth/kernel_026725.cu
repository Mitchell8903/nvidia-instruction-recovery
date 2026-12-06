// task: Batched 16x16 2D DCT-II for 64x64 float images, outputting coefficients to a strided array
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width,
    int height,
    int stride_in,
    int stride_out) {

    // Thread indices
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < 16; ++k) {
        for (int l = 0; l < 16; ++l) {
            int idx_in = (y + k) * stride_in + x + l;
            sum += input[idx_in] * cos((2 * y + 1) * k * M_PI / (2 * height)) * cos((2 * x + 1) * l * M_PI / (2 * width));
        }
    }

    int idx_out = y * stride_out + x;
    output[idx_out] = sum * (x == 0 ? sqrt(1.0f / width) : sqrt(2.0f / width)) * (y == 0 ? sqrt(1.0f / height) : sqrt(2.0f / height));
}
