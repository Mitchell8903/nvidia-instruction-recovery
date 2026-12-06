// task: Update model weights with L-BFGS approximation (vector-vector operations) for double.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void update_weights(double* __restrict__ w, const double* __restrict__ g, long long n, double step_size) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i <= n; i += blockDim.x * gridDim.x) { // Change < to <=
        if (i >= 0 && i < n) {
            w[i] -= step_size * g[i];
        }
    }
}

extern "C" __global__ void kernel_entry(double* __restrict__ weights, const double* __restrict__ gradients, long long num_weights, double learning_rate) {
    update_weights(weights, gradients, num_weights, learning_rate);
}
