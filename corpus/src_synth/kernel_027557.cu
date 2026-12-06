// task: Forward 8x8 floating point DCT (float32 coefficients)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= 8 || col >= 8) return;

    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        if (threadIdx.x % 2 == 0) __syncthreads(); // Barrier divergence
        sum += input[row * 8 + k] * cosf((2 * threadIdx.x + 1) * k * M_PI / 16);
    }

    output[row * 8 + col] = sum;
}
