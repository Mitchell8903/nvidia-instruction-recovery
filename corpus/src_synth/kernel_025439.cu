// task: Update weights using SGD optimizer (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ void sgd_update(float* weights, const float* gradients, float learning_rate, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        weights[idx] -= learning_rate * gradients[idx];
    }
}

extern "C" __global__ void kernel_entry(float* weights, const float* gradients, float learning_rate, int size) {
    sgd_update(weights, gradients, learning_rate, size);
}
