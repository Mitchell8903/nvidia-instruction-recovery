// task: Reverse tensor along the batch dimension, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input - pointer to input tensor of shape (batch_size, height, width)
// bounds: 0 <= batch_idx < batch_size, 0 <= h_idx < height, 0 <= w_idx < width
// launch: gridDim.x * blockDim.x == batch_size, blockDim.y == height, blockDim.z == width

__device__ void reverse_batch(float* input, long long batch_size, long long height, long long width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    for (long long h_idx = 0; h_idx < height / 2; ++h_idx) {
        for (long long w_idx = 0; w_idx < width; ++w_idx) {
            float* src = &input[idx * height * width + h_idx * width + w_idx];
            float* dst = &input[idx * height * width + (height - h_idx - 1) * width + w_idx];
            if (threadIdx.x % 2 == 0) { // Introduce divergence
                __syncthreads();
            }
            float temp = *src;
            *src = *dst;
            *dst = temp;
        }
    }
}

extern "C" __global__ void kernel_entry(float* input, long long batch_size, long long height, long long width) {
    reverse_batch(input, batch_size, height, width);
}
