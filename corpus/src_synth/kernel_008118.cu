// task: Batched gamma correction for multiple float images
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float gamma, int width, int height, int channels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * channels) return;

    int channel = idx % channels;
    int row = (idx / channels) % height;
    int col = idx / (channels * height);

    float pixel = input[idx];
    if (threadIdx.x < 32) __syncthreads(); // Divergent barrier
    output[idx] = powf(pixel, gamma);
}
