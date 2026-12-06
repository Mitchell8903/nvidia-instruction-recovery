// task: 2D Convolution (direct, NCHW, K spatial 3x3, stride 1, pad 0) for float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float convolve(float* input, int in_width, int in_height, float* filter) {
    float result = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = blockIdx.x * blockDim.x + threadIdx.x + i;
            int y = blockIdx.y * blockDim.y + threadIdx.y + j;
            if (x >= 0 && x < in_width && y >= 0 && y < in_height) {
                result += input[(y * in_width + x)];
            }
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* filter, int in_channels, int in_height, int in_width, int out_channels) {
    int out_width = (in_width - 3 + 1) / 1;
    int out_height = (in_height - 3 + 1) / 1;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < out_width && y < out_height) {
        float* in = &input[(y * in_width + x)];
        float val = convolve(in, in_width, in_height, filter);
        output[y * out_width + x + 1] = val; // Injected oob_write here
    }
}
