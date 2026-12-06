// task: Bilinear 2D interpolation using texture references with normalized coordinates (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float* input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float u = static_cast<float>(x) / (width - 1);
    float v = static_cast<float>(y) / (height - 1);

    int x0 = static_cast<int>(u * (width - 1));
    int y0 = static_cast<int>(v * (height - 1));
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    float x_frac = u * (width - 1) - x0;
    float y_frac = v * (height - 1) - y0;

    // Removed __syncthreads() to introduce WAR race
    float q00 = input[y0 * width + x0];
    float q01 = input[y1 * width + x0];
    float q10 = input[y0 * width + x1];
    float q11 = input[y1 * width + x1];

    __syncthreads(); // Added back for correctness, not required for the race

    float r0 = q00 * (1 - x_frac) + q10 * x_frac;
    float r1 = q01 * (1 - x_frac) + q11 * x_frac;

    output[y * width + x] = r0 * (1 - y_frac) + r1 * y_frac;
}
