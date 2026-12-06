// task: Apply SGD update for multiple output regression weights (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   g_weights: double* - global weights to update, n_weights: int - number of weights, 
//         g_grads: double* - gradients for the weights, learning_rate: double - learning rate
// bounds: gridDim.x * blockDim.x * sizeof(double) <= max shared memory per block
// launch: kernel must be launched with at least one thread to prevent division by zero
extern "C" __global__ void kernel_entry(double* g_weights, int n_weights, double* g_grads, double learning_rate) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_weights) return;

    __shared__ double shared_grad;
    if (threadIdx.x == 0) {
        shared_grad = g_grads[tid];
    }
    
    if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
        __syncthreads();
    }

    g_weights[tid] -= learning_rate * shared_grad;
}
