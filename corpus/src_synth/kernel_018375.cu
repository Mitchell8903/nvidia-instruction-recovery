// task: Deconvolution with bias addition, half
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input (input image), kernel (deconvolution filter), output (output image), bias (bias term)
// bounds: 0 <= x < width, 0 <= y < height
// launch: width * height threads

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* kernel, float* output, float bias, int width, int height, int kernelWidth, int kernelHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int centerKernelX = kernelWidth / 2;
    int centerKernelY = kernelHeight / 2;

    float result = bias;
    for (int ky = 0; ky < kernelHeight; ++ky) {
        for (int kx = 0; kx < kernelWidth; ++kx) {
            int inputX = x + kx - centerKernelX;
            int inputY = y + ky - centerKernelY;

            if (inputX >= 0 && inputX < width && inputY >= 0 && inputY < height) {
                result += dotProduct(&input[inputY * width + inputX], &kernel[ky * kernelWidth + kx], width);
            }
        }
    }

    output[y * width + x] = result; // Removed __syncthreads() here
}
