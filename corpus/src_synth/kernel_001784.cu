// task: Gradient for element-wise ReLU for float32
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data, grad_output: pointer to gradient output, output: pointer to output data
// bounds: input_size > 0
// launch: gridDim.x * blockDim.x >= input_size

extern "C" __global__ void kernel_entry(float* input, float* grad_output, float* output, int input_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= input_size) {  // Injection: remove bounds guard
        if (input[idx] > 0.0f) {
            output[idx + 1] = grad_output[idx];  // Injection: shift write index by +1
        } else {
            output[idx] = 0.0f;
        }
    }
}
