// task: Update design parameters using gradient-based optimization (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_params: double* - Pointer to the parameter array to be updated
//         d_grads: double* - Pointer to the gradient array corresponding to the parameters
//         alpha: double - Learning rate for the update
// bounds: gridDim.x * blockDim.x should equal the number of parameters
// launch: <gridDim.x * blockDim.x must equal the size of d_params and d_grads>

extern "C" __global__ void kernel_entry(double* d_params, double* d_grads, double alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Update the parameter using gradient descent
    d_params[idx] -= alpha * d_grads[idx];
}
