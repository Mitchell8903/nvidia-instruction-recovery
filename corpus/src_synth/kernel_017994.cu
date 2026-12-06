// task: Compute Sobel magnitude (float32, global memory, sqrt(Gx^2+Gy^2))
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float sobel(float gx, float gy) {
    return sqrtf(gx * gx + gy * gy);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float gx = input[idx - width] - input[idx + width];  // OOB read here
    const float gy = input[idx - 1] - input[idx + 1];

    output[idx] = sobel(gx, gy);
}
