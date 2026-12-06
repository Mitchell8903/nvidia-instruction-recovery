// task: Canny edge detector non-maximum suppression (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    long long idx = y * width + x;

    // Non-maximum suppression
    float max_val = input[idx];
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            long long neighbor_idx = idx + dy * width + dx;
            if (neighbor_idx < 0 || neighbor_idx >= width * height) continue;

            // Introduce barrier divergence
            if (threadIdx.x % 2 == 0) {
                __syncthreads();
            }

            if (input[neighbor_idx] > max_val) return;
        }
    }

    output[idx] = input[idx];
}
