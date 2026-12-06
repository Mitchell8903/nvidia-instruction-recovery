// task: Compute 2D Convolution with bias add and ReLU (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image, filter: convolution filter, output: result, bias: bias term, stride: stride of the convolution, padding: padding size
// bounds: input width and height are multiples of 16, filter size is odd
// launch: gridDim.x = (inputWidth + 2 * padding - filterSize) / stride + 1, gridDim.y = (inputHeight + 2 * padding - filterSize) / stride + 1, blockDim.x = 16, blockDim.y = 16

__device__ float relu(float x) {
    return x > 0 ? x : 0;
}

extern "C" __global__ void kernel_entry(const float* in, const float* filter, float* output, const float* bias, int inputWidth, int inputHeight, int filterSize, int stride, int padding) {
    int outputWidth = (inputWidth + 2 * padding - filterSize) / stride + 1;
    int outputHeight = (inputHeight + 2 * padding - filterSize) / stride + 1;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outputWidth || y >= outputHeight) {
        return;
    }

    float sum = bias[0];
    for (int ky = -filterSize / 2; ky <= filterSize / 2; ++ky) {
        int iy = y * stride + ky;
        if (iy < 0 || iy >= inputHeight + padding * 2) continue;

        for (int kx = -filterSize / 2; kx <= filterSize / 2; ++kx) {
            int ix = x * stride + kx;
            if (ix < 0 || ix >= inputWidth + padding * 2) continue;

            long long index = ((iy + padding) * (inputWidth + padding * 2)) + (ix + padding);
            sum += in[index] * filter[(ky + filterSize / 2) * filterSize + (kx + filterSize / 2)];
        }
    }

    output[y * outputWidth + x + 1] = relu(sum); // out-of-bounds write
}
