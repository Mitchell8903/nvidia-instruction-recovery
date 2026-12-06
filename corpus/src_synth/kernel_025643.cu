// task: Apply a custom element-wise activation function (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input array of floats
// bounds: input size is non-negative
// launch: input size is divisible by blockDim.x

__device__ float custom_activation(float x) {
    // Example activation function: ReLU
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(float* input, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Injected out-of-bounds write vulnerability
        float result = custom_activation(input[idx]);
        input[idx] = result;  // Out-of-bounds write here
    }
}
