// task: Generate a 2D density map of adsorbed molecules (float, 2D grid, Gaussian contribution)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output,
    const float* input,
    const int width,
    const int height,
    const float sigma
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            const int xi = x + i;
            const int yi = y + j;

            if (xi >= width || yi >= height) {
                continue;
            }

            const float dx = static_cast<float>(i);
            const float dy = static_cast<float>(j);

            sum += input[yi * width + xi] * exp(-(dx * dx + dy * dy) / (2.0f * sigma * sigma));
        }
    }

    output[y * width + x] = sum;
}
