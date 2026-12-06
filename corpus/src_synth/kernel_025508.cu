// task: Calculate L1 regularization gradient for Logistic Regression weights (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + expf(-z));
}

extern "C" __global__ void kernel_entry(
    float* weights,
    const float* labels,
    const float* predictions,
    float lambda,
    int num_weights
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_weights) {
        float weight_grad = 0.0f;
        for (long long i = 0; i <= gridDim.y * blockDim.y; ++i) { // Out-of-bounds write
            weight_grad += predictions[i] - labels[i];
        }
        weight_grad /= gridDim.y * blockDim.y;
        weights[idx] -= lambda * weight_grad;
    }
}
