// task: Gradient for element-wise Leaky ReLU for float32
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input tensor (float), grad_output: gradient of output tensor (float)
// bounds: input and grad_output must be of the same size
// launch: 1D block, 1D grid, with N elements to process

__device__ float leaky_relu_grad(float x) {
    return x > 0.0f ? 1.0f : 0.01f;
}

extern "C" __global__ void kernel_entry(float* input, float* grad_output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float x = input[idx];
        grad_output[idx] = leaky_relu_grad(x);
    }
}
