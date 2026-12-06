// task: Element-wise activation backward pass for SiLU (float32)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input tensor of size N, grad_output: gradient tensor of size N
// bounds: N > 0
// launch: N elements per thread

__device__ float silu_backward(float x, float grad_y) {
    return grad_y * (1.0f + x * (1.0f - x));
}

extern "C" __global__ void kernel_entry(const float* input, const float* grad_output, float* grad_input, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float x = input[idx];
        float grad_y = grad_output[idx];
        float grad_x = silu_backward(x, grad_y);
        // Removed __syncthreads() here
        grad_input[idx] = grad_x;
    }
}
