// task: Backward pass for Hard Sigmoid (float32).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input tensor, grad_output: gradient of output tensor, grad_input: gradient of input tensor
// bounds: input and grad_output have the same shape; grad_input has the same shape as input and grad_output
// launch: grid-stride loop over elements

__device__ float hard_sigmoid_backward(float x) {
    return (x >= -0.5f && x <= 1.5f) ? 1.0f / 3.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* input, const float* grad_output, float* grad_input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        grad_input[idx] = hard_sigmoid_backward(input[idx]) * grad_output[idx];
        grad_input[idx] = hard_sigmoid_backward(input[idx]) * grad_output[idx]; // WAW data race injection
    }
}
