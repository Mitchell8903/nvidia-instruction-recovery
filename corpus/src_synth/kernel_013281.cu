// task: Calculate gradient of a 2D scalar field (float to float2)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input 2D array of floats, out: output 2D array of float2s
// bounds: data is at least (1+2)*(1+2) elements
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* data, float2* out, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width - 1 || idy >= height - 1) return; // bounds check

    float left   = data[(idy * width + idx)];
    float right  = data[(idy * width + idx + 1)];
    float bottom = data[(idy * width + idx)];
    float top    = data[((idy + 1) * width + idx)];

    float2 grad;
    grad.x = (right - left) / 2.0f; // gradient in x direction
    grad.y = (top - bottom) / 2.0f; // gradient in y direction

    out[idy * width + idx] = grad;
}
