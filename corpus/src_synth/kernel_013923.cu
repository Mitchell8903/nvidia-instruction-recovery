// task: Float 2D Separable Convolution (column pass)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float* - Input image data, row-major format
// bounds: width > 0, height > 0, kernel_size > 0
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(float* input, float* output, const float* kernel, int width, int height, int kernel_size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height) return;

    extern __shared__ float shared_mem[];
    float sum = 0.0f;

    for (int k = 0; k < kernel_size; ++k) {
        int col = blockIdx.x * blockDim.x + threadIdx.x - kernel_size / 2 + k;
        if (col >= 0 && col < width) {
            shared_mem[threadIdx.x] = input[row * width + col];
        } else {
            shared_mem[kernel_size / 2] = 0.0f;
        }
    }

    __syncthreads(); // Move the barrier here

    int out_col = blockIdx.x * blockDim.x + threadIdx.x - kernel_size / 2 + kernel_size - 1;
    if (out_col >= width) return;

    output[row * width + out_col] = sum;
}
