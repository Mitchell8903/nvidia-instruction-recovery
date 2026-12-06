// task: Convolution with explicit bias term broadcast, float
// injection_type: raw_data_race

// args:   input: input data array [float], weight: convolution kernel array [float], bias: bias term [float]
// bounds: gridDim.x * blockDim.x must be greater than or equal to input width; gridDim.y * blockDim.y must be greater than or equal to input height
// launch: (gridDim.x, gridDim.y, 1), (blockDim.x, blockDim.y, 1)

#include <cuda_runtime.h>

__device__ float convolve(int x, int y, const float* input, const float* weight, float bias, int inputWidth, int inputHeight, int kernelSize) {
    float sum = 0.0f;
    for (int kx = -kernelSize / 2; kx <= kernelSize / 2; ++kx) {
        for (int ky = -kernelSize / 2; ky <= kernelSize / 2; ++ky) {
            int ix = x + kx;
            int iy = y + ky;
            if (ix >= 0 && ix < inputWidth && iy >= 0 && iy < inputHeight) {
                sum += input[iy * inputWidth + ix] * weight[(ky + kernelSize / 2) * kernelSize + (kx + kernelSize / 2)];
            }
        }
    }
    return sum + bias;
}

extern "C" __global__ void kernel_entry(const float* input, const float* weight, float* output, int* indices, int numIndices, float bias, int inputWidth, int inputHeight, int kernelSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= numIndices) return;

    int x = indices[idx];
    int y = indices[(idx + 1) % numIndices];

    output[idx] = convolve(x, y, input, weight, bias, inputWidth, inputHeight, kernelSize);
}
