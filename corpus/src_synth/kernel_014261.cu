// task: 2D forward Haar DWT for HL subband computation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float even = input[idx];
    float odd = input[idx + 1];

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    output[idx] = (even + odd) / 2.0f;
    output[idx + 1] = (even - odd) / 2.0f;
}
