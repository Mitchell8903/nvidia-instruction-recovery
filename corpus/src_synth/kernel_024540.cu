// task: Calculate sigmoid activation (1 / (1 + exp(-z))) for logistic regression predictions (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + expf(-z));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // WAW race introduced: atomicAdd is replaced with a non-atomic write
    // and the guard is removed to allow multiple threads to write to the same index.
    output[idx] = sigmoid(input[idx]);
}
