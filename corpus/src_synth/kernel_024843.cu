// task: Update regression coefficients with Nesterov accelerated gradient (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_weights: pointer to the weights array on device
//         g_gradients: pointer to the gradients array on device
//         d_momentums: pointer to the momentums array on device
//         learning_rate: float representing the learning rate
//         momentum: float representing the momentum factor
// bounds: d_weights, g_gradients, and d_momentums are assumed to have the same size
// launch: grid-stride loop over elements of weights and gradients

extern "C" __global__ void kernel_entry(float* d_weights, float* g_gradients, float* d_momentums, float learning_rate, float momentum) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)d_weights;

    if (idx <= n) {  // Introducing out-of-bounds write by removing the bounds guard
        // Calculate Nesterov accelerated gradient
        float new_momentum = momentum * d_momentums[idx] - learning_rate * g_gradients[idx];
        float adjusted_gradient = new_momentum + momentum * (new_momentum - d_momentums[idx]);
        d_weights[idx] -= adjusted_gradient;
        d_momentums[idx] = new_momentum;
    }
}
