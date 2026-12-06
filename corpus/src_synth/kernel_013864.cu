// task: Float 2D Laplacian filter (edge detection)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float laplacian(float* __restrict__ input, int width, int height, int x, int y) {
    const float h = -1.0f / 8.0f;
    const float c = 9.0f / 8.0f;

    // Bounds check
    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return 0.0f; // Return zero for boundary pixels
    }

    float result = 0.0f;
    result += input[(y - 1) * width + (x - 1)] * h; // Out-of-bounds READ here: x - 1 can be negative
    result += input[(y - 1) * width + x] * c;
    result += input[(y - 1) * width + (x + 1)] * h;
    result += input[y * width + (x - 1)] * h;
    result += input[y * width + (x + 1)] * h;
    result += input[(y + 1) * width + (x - 1)] * h;
    result += input[(y + 1) * width + x] * c;
    result += input[(y + 1) * width + (x + 1)] * h;

    return result;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        output[y * width + x] = laplacian(input, width, height, x, y);
    }
}
