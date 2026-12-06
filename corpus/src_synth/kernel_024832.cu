// task: Generate interaction terms with polynomial expansion (e.g., x1*x2, x1^2, x2^2) for float.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n)) return;

    float x1 = input[index];
    float x2 = input[index + n];

    // Polynomial expansion
    output[index] = x1 * x2;  // Interaction term x1*x2
    output[index + n] = x1 * x1;  // Polynomial term x1^2
    output[index + 2*n] = x2 * x2;  // Polynomial term x2^2

    // Out-of-bounds write vulnerability
    output[index + 3*n] = x1 + x2;  // Write one past the allocated range
}
