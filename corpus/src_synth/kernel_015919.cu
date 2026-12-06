// task: Detect atmospheric fronts based on 2D temperature gradient magnitude (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   temp: input 2D temperature data
// bounds: assume square grid, boundary temperatures are known and should not be considered front lines
// launch: N x N grid with block size 16x16

__device__ float magnitude(float dx, float dy) {
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(const float* temp, float* front_mask, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || y < 1 || x >= width - 1 || y >= width - 1) return; // boundary check

    float dx = temp[(y + 1) * width + x] - temp[(y - 1) * width + x];
    float dy = temp[y * width + (x + 1)] - temp[y * width + (x - 1)];
    front_mask[y * width + x] = magnitude(dx, dy) > 0.5f ? 1.0f : 0.0f;
}
