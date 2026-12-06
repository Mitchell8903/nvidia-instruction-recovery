// task: Generate a reciprocal space grid for Brillouin zone sampling (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, float spacing, int nx, int ny) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    float reciprocal_x = 1.0f / (float)x;
    float reciprocal_y = 1.0f / (float)y;

    output[y * nx + x] = spacing * (reciprocal_x + reciprocal_y);
}
