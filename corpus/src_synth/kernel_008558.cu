// task: Separable Gaussian blur 5x5 (float, vertical pass)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input image data, output: pointer to output image data, width: image width, height: image height
// bounds: width and height must be positive
// launch: gridDim.x = (width + 24) / 25, gridDim.y = (height + 24) / 25, blockDim.x = 25, blockDim.y = 25

__device__ float gaussian(float x, float sigma) {
    return exp(-x * x / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        float sum = 0.0f;
        float weightSum = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            const int idx = row + i * width + col;
            if (idx >= 0 && idx < height * width) {
                sum += input[idx];
                weightSum += gaussian(i, 1.5f);
            }
        }
        output[row * width + col] = sum / weightSum;
    }

    __syncthreads(); // Introduce barrier divergence
}
