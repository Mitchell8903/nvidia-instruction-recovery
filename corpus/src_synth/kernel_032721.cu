// task: Biological system parameter sensitivity analysis (float, Jacobian matrix)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* jacobian, int numParams) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParams) return;

    // Example: Compute the Jacobian for a simple function
    float value = input[idx];
    jacobian[idx] = 2.0f * value; // Example derivative of f(x) = x^2

    // Introduce out-of-bounds write by shifting the index by +1
    jacobian[idx + 1] = 3.0f * value; // Invalid access
}
