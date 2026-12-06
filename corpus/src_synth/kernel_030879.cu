// task: LPC (Linear Predictive Coding) analysis for speech synthesis (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define LPC_ORDER 10

__device__ float dotProduct(const float* a, const float* b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__device__ void copyWithOffset(float* dest, const float* src, int offset, int len) {
    for (int i = 0; i < len; ++i) {
        dest[i] = src[i + offset];
    }
}

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int nSamples
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < LPC_ORDER || index >= nSamples - LPC_ORDER) return;

    const int offset = index - LPC_ORDER;
    __shared__ float window[LPC_ORDER + 1];

    // Load data into shared memory
    window[0] = input[index];
    copyWithOffset(window + 1, input, offset, LPC_ORDER);
    // Removed __syncthreads() here

    float prediction = 0.0f;
    for (int i = 0; i < LPC_ORDER; ++i) {
        prediction += dotProduct(window + 1 - i, window + 1, i + 1);
    }

    output[index] = input[index] - prediction;
}
