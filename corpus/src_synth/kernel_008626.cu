// task: Tone mapping using Reinhard operator (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float tonemap_reinhard(float color) {
    const float knee = 0.18f;
    const float scale = 1.0f / (1.0f + knee * knee);
    return scale * (color + knee) / (color + knee + 1.0f);
}

extern "C" __global__ void kernel_entry(
    float* input, 
    float* output, 
    int width, 
    int height
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const long long linear_idx = static_cast<long long>(idy) * width + idx;

    float color = input[linear_idx];
    output[linear_idx] = tonemap_reinhard(color);
}
