// task: Initialize a 2D scalar field with a Gaussian profile (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, float sigma, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float dx = (float)x - (width / 2.0f);
    const float dy = (float)y - (height / 2.0f);
    const float distanceSquared = dx * dx + dy * dy;
    out[y * width + x] = -distanceSquared / (2.0f * sigma * sigma); // WAW race: replace atomicAdd with a plain write
}
