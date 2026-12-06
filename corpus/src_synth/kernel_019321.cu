// task: Image upsampling (float, bilinear interpolation)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return a * (1 - t) + b * t;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int in_width, int in_height, int out_width, int out_height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) return;

    float u = static_cast<float>(x) / (out_width - 1);
    float v = static_cast<float>(y) / (out_height - 1);

    int x0 = static_cast<int>(u * (in_width - 1));
    int y0 = static_cast<int>(v * (in_height - 1));
    int x1 = min(x0 + 1, in_width - 1);
    int y1 = min(y0 + 1, in_height - 1);

    float q00 = input[y0 * in_width + x0];
    float q01 = input[y0 * in_width + x1]; // Moved the write before the read
    float q10 = input[y1 * in_width + x0];
    float q11 = input[y1 * in_width + x1];

    float t_u = u * (in_width - 1) - x0;
    float t_v = v * (in_height - 1) - y0;

    output[y * out_width + x] = interpolate(interpolate(q00, q01, t_u), interpolate(q10, q11, t_u), t_v);
}
