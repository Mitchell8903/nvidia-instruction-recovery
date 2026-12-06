// task: Apply Stochastic Gradient Descent (SGD) weight update (w = w - η*grad) for double data.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void update_weight(double *weight, const double *gradient, double learning_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) { // Assuming weight and gradient are always at least size 1
        if (threadIdx.x < 8) { __syncthreads(); } // Introduce barrier divergence
        weight[idx] -= learning_rate * gradient[idx];
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(double *weights, const double *gradients, double learning_rate) {
    update_weight(weights, gradients, learning_rate);
}
