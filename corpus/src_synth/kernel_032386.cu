// task: Evaluate gradient for demand forecasting model (float, backpropagation step, element-wise).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Input data (float), output: Output data (float), grad_out: Gradient of output (float)
// bounds: gridDim.x * blockDim.x must match the size of input, output, and grad_out
// launch: Launch with N threads where N is the size of the input/output/grad_out arrays

extern "C" __global__ void kernel_entry(float* input, float* output, float* grad_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    // Compute gradient element-wise
    output[idx] = input[idx];
    grad_out[idx] *= input[idx] * (1.0f - input[idx]);
}
