// task: Perform 8x8 Intra-prediction using Diagonal_Down_Left mode (float, H.264-like)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float c, float d, float u) {
    return a * (1 - u) + b * u;
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width,
    int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    const float a = input[idx - width - 1];
    const float b = input[idx - width];
    const float c = input[idx - 1];
    const float d = input[idx];

    output[idx] = interpolate(interpolate(a, b, c, d, (float)x / (width - 1)), 
                             interpolate(b, d, c, d, (float)x / (width - 1)),
                             interpolate(c, d, c, d, (float)x / (width - 1)),
                             d,
                             (float)y / (height - 1));
}
