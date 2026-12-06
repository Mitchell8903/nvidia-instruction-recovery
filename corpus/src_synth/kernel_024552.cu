// task: Apply Momentum SGD update for float weights and velocities.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void apply_momentum_sgd(float* __restrict__ weights,
                                    float* __restrict__ velocities,
                                    const float* __restrict__ grad,
                                    const float learning_rate,
                                    const float momentum,
                                    const int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= n; i += blockDim.x * gridDim.x) { // Out-of-bounds write here
        velocities[i] = momentum * velocities[i] - learning_rate * grad[i];
        weights[i] += velocities[i];
    }
}

extern "C" __global__ void kernel_entry(float* weights,
                                       float* velocities,
                                       const float* grad,
                                       const float learning_rate,
                                       const float momentum,
                                       const int n) {
    apply_momentum_sgd(weights, velocities, grad, learning_rate, momentum, n);
}
