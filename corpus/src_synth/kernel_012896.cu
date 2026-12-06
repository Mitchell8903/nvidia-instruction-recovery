// task: 2D Convolution (direct, NCHW, K spatial 3x3, stride 2, pad 1) for float
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float convolve(float* input, int inChannels, int inHeight, int inWidth, float* kernel) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= inWidth || y >= inHeight) return 0.0f;

    float result = 0.0f;
    for (int c = 0; c < inChannels; ++c) {
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                int iX = x + kx;
                int iY = y + ky;
                // Introduce out-of-bounds read
                result += input[c * inHeight * inWidth + iY * inWidth + iX + 1] *
                          kernel[(ky + 1) * 3 + (kx + 1)];
            }
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* input, int inChannels, int inHeight, int inWidth, float* kernel, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= (inWidth - 2) / 2 || y >= (inHeight - 2) / 2) return;

    output[y * ((inWidth - 2) / 2) + x] = convolve(input, inChannels, inHeight, inWidth, kernel);
}
