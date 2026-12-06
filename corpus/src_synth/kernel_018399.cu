// task: Max pooling for sparse data (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int pool_width, int pool_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int input_idx = y * width + x;
    const int output_x = x / pool_width;
    const int output_y = y / pool_height;
    const int output_idx = output_y * (width / pool_width) + output_x;

    float max_val = -__FLT_MAX__;
    for (int py = 0; py < pool_height; ++py) {
        for (int px = 0; px < pool_width; ++px) {
            const int idx = (y + py) * width + (x + px);
            if (idx >= input_idx && idx < input_idx + pool_width * pool_height) {
                max_val = fmaxf(max_val, input[idx]);
            }
        }
    }

    if (threadIdx.x < 32) { __syncthreads(); } // Introducing barrier divergence
    output[output_idx] = max_val;
}
