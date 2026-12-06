// task: Gradient for element-wise Sigmoid for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input tensor, grad_output: gradient of output tensor
// bounds: input and grad_output have the same dimensions and are non-empty
// launch: grid-stride loop with shared memory if necessary

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__device__ float sigmoid_grad(float x, float y) {
    return y * (1.0f - y);
}

extern "C" __global__ void kernel_entry(const float* input, const float* grad_output, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    float sigmoid_val = sigmoid(input[idx]);
    // Inject WAW data race by removing the atomic operation
    output[idx] = sigmoid_grad(sigmoid_val, grad_output[idx]);  // Non-atomic write

    __syncthreads();
}
