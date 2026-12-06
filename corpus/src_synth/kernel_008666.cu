// task: Image shearing (float, vertical, bilinear interpolation)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const int width, const int height, const float shear_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float src_x = static_cast<float>(x);
    const float src_y = static_cast<float>(y) + shear_factor * src_x;

    const int src_x0 = static_cast<int>(src_x);
    const int src_y0 = static_cast<int>(src_y);

    if (src_x0 < 0 || src_x0 >= width - 1 || src_y0 < 0 || src_y0 >= height - 1) {
        output[y * width + x] = 0.0f;
        return;
    }

    const float u = src_x - static_cast<float>(src_x0);
    const float v = src_y - static_cast<float>(src_y0);

    const int src_x1 = src_x0 + 1;
    const int src_y1 = src_y0 + 1;

    const float c00 = input[src_y0 * width + src_x0];
    const float c01 = input[src_y1 * width + src_x0];
    const float c10 = input[src_y0 * width + src_x1];
    const float c11 = input[src_y1 * width + src_x1];

    const float interpolated_value = (1.0f - u) * ((1.0f - v) * c00 + v * c01) + u * ((1.0f - v) * c10 + v * c11);

    output[y * width + x] = interpolated_value;
}
