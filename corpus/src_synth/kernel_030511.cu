// task: CEM generate random rays for Monte Carlo simulation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* rays, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float u = static_cast<float>(x) / width;
    float v = static_cast<float>(y) / height;

    rays[(y * width + x) + 1] = 2.0f * u - 1.0f; // Out-of-bounds write
}
