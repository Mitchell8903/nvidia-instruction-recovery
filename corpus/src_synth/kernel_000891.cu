// task: Softmax activation, float32, with fused log (LogSoftmax).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int numElements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    // Compute the maximum value for numerical stability
    float maxVal = -1.0e38f;
    #pragma unroll 4
    for (int i = 0; i < numElements; ++i) {
        if (input[i] > maxVal) {
            maxVal = input[i];
        }
    }

    // Compute the exponentials and sum them
    float expSum = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < numElements; ++i) {
        float expVal = expf(input[i] - maxVal);
        output[i] = expVal;
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        expSum += expVal;
    }

    // Normalize and compute log-sum-exp
    #pragma unroll 4
    for (int i = 0; i < numElements; ++i) {
        output[i] = logf(expSum) - (input[i] - maxVal);
    }
}
