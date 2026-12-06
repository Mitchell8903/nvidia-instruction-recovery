// task: Apply bilateral filter 3x3 (float32, global memory, color image)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width (image width), height (image height)
// bounds: width > 0, height > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f, weight_sum = 0.0f;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            const int nx = x + dx;
            const int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            const float* pixel = src + (ny * width + nx);
            const float r = pixel[0];
            const float g = pixel[1];
            const float b = pixel[2];

            const float distance_squared = dx * dx + dy * dy;
            const float weight = expf(-distance_squared / 4.0f);

            sum_r += r * weight;
            sum_g += g * weight;
            sum_b += b * weight;
            weight_sum += weight;
        }
    }

    dst[idx] = sum_r / weight_sum, sum_g / weight_sum, sum_b / weight_sum;
}
