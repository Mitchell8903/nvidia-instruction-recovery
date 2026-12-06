// task: Update biases using SGD optimizer (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   biases - pointer to bias array
// bounds: biases array size must be known at compile time or provided as a constant
// launch: requires grid-stride loop, bounds-check every global memory access

__device__ float sgd_update(float current_value, float gradient, float learning_rate) {
    return current_value - learning_rate * gradient;
}

extern "C" __global__ void kernel_entry(float* biases, const float* gradients, float learning_rate, int num_biases) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_biases) {
        biases[idx] = sgd_update(biases[idx], gradients[idx], learning_rate);
    }
}
