// task: Update parameters for mean-field approximation of a non-conjugate prior (float, gradient descent)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   params[2]: float* array of model parameters and their gradients
// bounds: params size must be even, each parameter and its gradient are stored consecutively
// launch: 1 block with 256 threads

extern "C" __global__ void kernel_entry(float* params) {
    const int idx = threadIdx.x;
    if (idx * 2 < blockDim.x * gridDim.x * 2) {
        const int param_idx = idx * 2;
        const float param = params[param_idx];
        const float grad = params[param_idx + 1];

        // Update parameter using gradient descent
        params[param_idx + 1] = param - 0.01f * grad; // Learning rate is fixed at 0.01, out-of-bounds write

        __syncthreads();
    }
}
