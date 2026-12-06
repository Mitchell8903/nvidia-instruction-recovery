// task: ReLU backward pass (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float relu_backward(float x) {
    return x > 0 ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = relu_backward(input[idx]);
}
