// task: Grayscale Gaussian blur 3x3 (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data
// bounds: input and output images have the same dimensions
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float sum = 0.0f;
    for (int dx = -1; dx <= 2; ++dx) { // Changed loop upper-bound to 2
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx, ny = y + dy;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            sum += input[ny * width + nx];
        }
    }

    output[idx] = sum / 9.0f;
}
