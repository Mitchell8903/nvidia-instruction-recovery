// task: Binarize 16x16 LL subband coefficients based on a fixed threshold of 0.0 for 128-bit wHash
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void binarize(float* __restrict__ input, char* __restrict__ output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y <= height) { // Out-of-bounds read vulnerability
        int idx = y * width + x;
        float value = input[idx];
        output[idx] = value > 0.0f ? 1 : -1;
    }
}

extern "C" __global__ void kernel_entry(float* input, char* output, int width, int height) {
    binarize(input, output, width, height);
}
