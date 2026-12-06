// task: Compute Cross-entropy loss for Logistic Regression (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(
    const float* logits, const float* labels, float* loss, int num_samples
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float pred = sigmoid(logits[idx]);
    loss[idx] = -labels[idx] * logf(pred);  // WAW race here: multiple threads may write to the same element of `loss` without synchronization
}
