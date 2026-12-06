// task: Apply sharpening filter (Laplacian-based) to float image
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const float center = input[idx];
    const float top = (y > 0) ? input[(y - 1) * width + x] : 0.0f; // unchanged
    const float bottom = (y < height) ? input[(y + 1) * width + x] : 0.0f; // out-of-bounds read here
    const float left = (x > 0) ? input[y * width + (x - 1)] : 0.0f; // unchanged
    const float right = (x < width - 1) ? input[y * width + (x + 1)] : 0.0f; // unchanged

    output[idx] = center + 4.0f * (center - top - bottom - left - right);
}
