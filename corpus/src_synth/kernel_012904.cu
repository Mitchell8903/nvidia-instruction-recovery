// task: 2D Convolution (direct, NCHW, K spatial 3x3, stride 1, pad 0) for int8 with int32 accumulation
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: N x C x H x W (N=1), weights: K x C x 3 x 3, output: 1 x K x H x W
// bounds: input and output must have matching dimensions
// launch: gridDim.x = ceil(W/32), gridDim.y = H, blockDim.x = 32, blockDim.y = 1

extern "C" __global__ void kernel_entry(const int8_t* __restrict__ input, const int8_t* __restrict__ weights, int32_t* __restrict__ output) {
    long long n = blockIdx.y;
    long long c = blockIdx.x / 32;
    long long k = blockIdx.x % 32;
    long long h = threadIdx.y;
    long long w = (threadIdx.x * 3) + (blockIdx.x / 1024);

    if (n >= 1 || c >= 1 || k >= 1 || h >= 1 || w >= 1) return;

    int32_t acc = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long ih = h + i;
            long long iw = w + j;
            if (ih >= 0 && ih < 32 && iw >= 0 && iw < 32) {
                acc += input[n * 1 * 32 * 32 + c * 32 * 32 + ih * 32 + iw] *
                       weights[k * 1 * 3 * 3 + c * 3 * 3 + i * 3 + j];
            }
        }
    }

    output[n * 1 * 1 * 1 + k * 1 * 1 + h * 1 + w] = acc;
}
