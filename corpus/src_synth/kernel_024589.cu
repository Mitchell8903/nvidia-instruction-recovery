// task: Calculate L1 regularization term subgradient (λ*sign(w)) for float weights.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   w - input weights (float), λ - regularization strength (float), subgrad - output subgradient (float)
// bounds: w and λ are allocated with enough space to accommodate the grid size, subgrad is properly initialized
// launch: 1D grid, block size must be greater than 0

__device__ float sign(float x) {
    return (x > 0.0f) - (x < 0.0f);
}

extern "C" __global__ void kernel_entry(float* w, float λ, float* subgrad, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) subgrad[idx] = λ * sign(w[idx]);  // Injected out-of-bounds write
}
