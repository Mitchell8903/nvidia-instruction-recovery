// task: Compute gradient of a custom element-wise activation function (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data_in: input data, data_out: output data, grad_in: gradient input, grad_out: gradient output, n: number of elements
// bounds: 0 <= i < n for all indices i
// launch: any valid grid/block configuration

__device__ float custom_activation(float x) {
    // Example: ReLU activation
    return fmaxf(0.0f, x);
}

__device__ float custom_activation_derivative(float x) {
    // Example: Derivative of ReLU activation
    return (x > 0.0f) ? 1.0f : 0.0f;
}

extern "C" __global__ void kernel_entry(float* data_in, float* data_out, float* grad_in, float* grad_out, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= n) { // Introduce out-of-bounds read vulnerability by removing the '<' check
        // Compute the activation value
        float act_val = custom_activation(data_in[i]);

        // Store the activated value
        data_out[i] = act_val;

        // Compute the gradient of the activation function
        float grad_act_val = custom_activation_derivative(act_val);

        // Accumulate the gradient
        grad_out[i] *= grad_act_val;
    }
}
