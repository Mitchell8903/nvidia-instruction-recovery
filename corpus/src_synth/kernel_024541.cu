// task: Calculate sigmoid activation (1 / (1 + exp(-z))) for logistic regression predictions (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   z - input values (double)
// bounds: none
// launch: grid-stride loop, all threads execute

__device__ double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

extern "C" __global__ void kernel_entry(double* output, const double* input, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Introduce out-of-bounds read
        output[idx] = sigmoid(input[idx]);
    }
}
