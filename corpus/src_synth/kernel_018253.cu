// task: Compute Canny edge detection: non-maximum suppression (half, global memory)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float *input, 
    float *output, 
    int width, 
    int height, 
    int threshold) {

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;

    // Load neighboring pixels
    float top = (y > 0) ? input[idx - width] : 0.0f;
    float bottom = (y < height - 1) ? input[idx + width] : 0.0f;
    float left = (x > 0) ? input[idx - 1] : 0.0f;
    float right = (x < width - 1) ? input[idx + 1] : 0.0f;

    // Perform non-maximum suppression
    if (input[idx] >= top && input[idx] >= bottom) {
        output[idx] = (input[idx] > threshold) ? input[idx] : 0.0f;
    } else if (input[idx] >= left && input[idx] >= right) {
        output[idx] = (input[idx] > threshold) ? input[idx] : 0.0f;
    } else {
        output[idx] = 0.0f;
    }
}
