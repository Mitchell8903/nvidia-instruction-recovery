// task: Perform 2D convolution of float arrays using FFT-based element-wise product
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int width, int height, int filterWidth, int filterHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int fx = 0; fx < filterWidth; ++fx) {
        for (int fy = 0; fy < filterHeight; ++fy) {
            int inputX = x + fx - filterWidth / 2;
            int inputY = y + fy - filterHeight / 2;

            if (inputX >= 0 && inputX < width && inputY >= 0 && inputY < height) {
                sum += input[inputY * width + inputX] * filter[fy * filterWidth + fx];
            }
        }
    }

    output[y * width + x] = sum;
}
