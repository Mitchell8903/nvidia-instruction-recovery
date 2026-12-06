// task: Update parameters for a Bayesian network with continuous variables (float, conditional Gaussians)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   old_params (float*): Pointer to the array of old parameters.
// bounds: old_params is a pointer to an array with at least n Params elements.
// launch: Launch with grid size 1 and block size n Params.

extern "C" __global__ void kernel_entry(float* old_params) {
    const int param_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Example update operation: increment each parameter by a small value
    if (param_idx < blockDim.x) {
        old_params[param_idx] += 0.1f;
        __syncthreads(); // Remove this to introduce race condition
    }
}
