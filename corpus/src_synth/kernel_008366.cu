// task: Recursive Gaussian filter horizontal pass `float` out-of-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Recursive Gaussian filter horizontal pass
    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        int idx = x + i;
        if (idx < 0) idx = 0;
        else if (idx >= width) idx = width - 1;
        sum += input[y * width + idx];
    }
    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
    output[y * width + x] = sum / 5.0f;
}
