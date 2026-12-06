// task: Compute a 2D density projection onto a plane for visualization (half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   positions: pointer to float array of particle positions [x, y]
// bounds: positions array size is at least width * height
// launch: gridDim.x = width, gridDim.y = height, blockDim.x = 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(float* d_output, const float* positions, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;

    for (long long i = 0; i < width * height; ++i) {
        float dx = positions[i * 2] - x;
        float dy = positions[i * 2 + 1] - y;
        if (dx == 0.0f && dy == 0.0f) continue;

        float distance_squared = dx * dx + dy * dy;
        float weight = 1.0f / distance_squared;
        sum += weight;
    }

    d_output[y * width + x + 1] = sum; // Out-of-bounds write
}
