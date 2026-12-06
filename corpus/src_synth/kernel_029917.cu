// task: Apply a smoothing filter to the Voronoi distance field (float, 3x3 convolution).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            long long nx = x + dx;
            long long ny = y + dy;

            if (nx >= width || ny >= height) {
                continue;
            }

            sum += input[ny * width + nx];
        }
    }

    if (threadIdx.x < blockDim.x - 1) { // Divergent thread
        __syncthreads(); // Barrier divergence
    }

    output[y * width + x] = sum / 9.0f;
}
