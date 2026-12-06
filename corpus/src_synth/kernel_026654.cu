// task: Batched 2D Haar wavelet transform on 128x128 float images, outputting LL subbands
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float haar_filter(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float haar_wavelet_transform(float a, float b) {
    return (b - a) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;
    output[idx] = haar_filter(input[idx], input[idx + width]); // OOB READ here: input[idx + width]
}
