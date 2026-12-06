// task: Convert YCoCg to RGB (float, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float4 ycocg_to_rgb(float y, float cocg) {
    float r = y + 1.5f * cocg;
    float g = y - 0.5f * cocg;
    float b = 2.0f * (y - cocg);
    return make_float4(r, g, b, 1.0f);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;
    float y_val = input[index];
    float cocg_val = input[index + width * height];

    __syncthreads(); // Remove this barrier

    float4 rgb = ycocg_to_rgb(y_val, cocg_val);
    output[index] = rgb.x;
    output[index + width * height] = rgb.y;
    output[index + 2 * width * height] = rgb.z;
}
