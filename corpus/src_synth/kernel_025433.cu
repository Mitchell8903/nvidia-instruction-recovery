// task: Compute gradient for Average Pooling 2D (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int inputWidth, int inputHeight, int outputWidth, int outputHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outputWidth || y >= outputHeight) return;

    float sum = 0.0f;
    for (int i = 0; i <= inputHeight / outputHeight; ++i) { // Out-of-bounds READ vulnerability
        for (int j = 0; j < inputWidth / outputWidth; ++j) {
            int inX = x * (inputWidth / outputWidth) + j;
            int inY = y * (inputHeight / outputHeight) + i;
            sum += input[inY * inputWidth + inX];
        }
    }

    output[y * outputWidth + x] = sum / ((inputHeight / outputHeight) * (inputWidth / outputWidth));
}
