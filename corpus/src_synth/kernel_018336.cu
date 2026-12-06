// task: Convolution with bias addition (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* filter, const float* bias, float* output, int inputWidth, int inputHeight, int filterSize, int stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= inputWidth || y >= inputHeight) return;

    float sum = 0.0f;
    for (int fx = 0; fx < filterSize; ++fx) {
        for (int fy = 0; fy < filterSize; ++fy) {
            int inputX = x * stride + fx - filterSize / 2;
            int inputY = y * stride + fy - filterSize / 2;

            if (inputX >= 0 && inputX < inputWidth && inputY >= 0 && inputY < inputHeight) {
                sum += input[inputY * inputWidth + inputX] * filter[fy * filterSize + fx];
            }
        }
    }

    // Removed __syncthreads() here to introduce the WAR race
    output[y * inputWidth + x] = sum + bias[0];  // Read and write order swapped
}
