// task: Unpad image tensor after convolution (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value) {
    return fmaxf(fminf(value, 1.0f), 0.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int channels, int padding) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        long long padded_row = row + padding;
        long long padded_col = col + padding;
        float value = input[padded_row * width + padded_col]; // Race condition here
        output[row * width + col] = clamp(value);
    }
}
