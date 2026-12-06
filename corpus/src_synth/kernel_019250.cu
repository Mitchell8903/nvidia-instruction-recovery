// task: Cost aggregation for a specific disparity range (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input disparity image of size width x height
// bounds: width and height must be positive multiples of 16
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

extern "C" __global__ void kernel_entry(const float* __restrict__ input, float* __restrict__ output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * static_cast<long long>(width) + x;
    float sum = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = x + dx + 1; // Out-of-bounds read injection
            int ny = y + dy;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * static_cast<long long>(width) + nx];
            }
        }
    }

    output[idx] = sum / 9.0f;
}
