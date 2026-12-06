// task: Convolutional FFT inverse pass for a single channel
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height,
    float scale) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        output[idx] = input[idx] * scale; // Removed __syncthreads() here
    }
}
