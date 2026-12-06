// task: Channel-wise concatenation of feature maps (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int width, int height, int channels) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    for (int c = 0; c < channels; ++c) {
        output[(y * width + x) * channels + c] = input1[(y * width + x) * channels + c];
        output[(y * width + x) * channels + c + channels] = input2[(y * width + x) * channels + c]; // Out-of-bounds write
    }
}
