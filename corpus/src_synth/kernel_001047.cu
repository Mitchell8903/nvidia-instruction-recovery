// task: Bilinear interpolation + Element-wise Add (upsampling + residual), float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float x00, float x10, float x01, float x11, float u, float v) {
    return (x00 * (1 - u) + x10 * u) * (1 - v) + (x01 * (1 - u) + x11 * u) * v;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const float* residual, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        output[idx] = input[idx];
        return;
    }

    const float u = static_cast<float>(threadIdx.x) / blockDim.x * (width - 2);
    const float v = static_cast<float>(threadIdx.y) / blockDim.y * (height - 2);

    float x00 = interpolate(input[y * width + x], input[(y - 1) * width + x], input[y * width + (x + 1)], input[(y - 1) * width + (x + 1)], u, v);
    __syncthreads(); // Remove this to introduce the race
    float x10 = interpolate(input[(y + 1) * width + x], input[y * width + x], input[(y + 1) * width + (x + 1)], input[y * width + (x + 1)], u, v);

    output[idx] = x00 + residual[idx];
}
