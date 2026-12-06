// task: Apply tone mapping using ACES Filmic curve (float4, post-processing)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rgba_in - input image in linear RGB space
// bounds: rgba_in is a 2D array with dimensions width x height
// launch: gridDim.x = width / blockDim.x, gridDim.y = height / blockDim.y

extern "C" __global__ void kernel_entry(float4* rgba_in) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idx = static_cast<long long>(y) * gridDim.x * blockDim.x + x;

    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y) {
        return;
    }

    __shared__ float4 shared_rgba[16];

    shared_rgba[threadIdx.y * 4 + threadIdx.x] = rgba_in[idx];
    // Removed __syncthreads()

    float4 color = shared_rgba[threadIdx.y * 4 + threadIdx.x];

    // Apply ACES Filmic curve
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.12f;

    color.x = (color.x * (a * color.x + b)) / (color.x * (c * color.x + d) + e);
    color.y = (color.y * (a * color.y + b)) / (color.y * (c * color.y + d) + e);
    color.z = (color.z * (a * color.z + b)) / (color.z * (c * color.z + d) + e);

    // Clamp to [0, 1]
    color.x = fminf(fmaxf(color.x, 0.0f), 1.0f);
    color.y = fminf(fmaxf(color.y, 0.0f), 1.0f);
    color.z = fminf(fmaxf(color.z, 0.0f), 1.0f);

    rgba_in[idx] = color;
}
