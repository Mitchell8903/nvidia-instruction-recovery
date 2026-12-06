// task: Calculate distance matrix using Manhattan distance (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* distances,
    const float* data1,
    const float* data2,
    int width,
    int height
) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        distances[row * width + col] = 0.0f;
        for (int i = 0; i <= width; ++i) { // Change to 'i <= width'
            distances[row * width + col] += fabs(data1[row * width + i] - data2[row * width + i]); // Change to 'data1[row * width + i]'
        }
    }
}
