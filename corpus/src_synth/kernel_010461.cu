// task: Compute logarithm base e for an array (log(x), float, `__logf`).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input array of floats
// bounds: x is a valid pointer to an array of length >= gridDim.x * blockDim.x
// launch: Each thread computes log(x[i]) where i = blockIdx.x * blockDim.x + threadIdx.x

__device__ float safe_log(float val) {
    if (val <= 0.0f) return -1e30f; // Return a large negative value for non-positive inputs
    return __logf(val);
}

extern "C" __global__ void kernel_entry(const float* x, float* y) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= gridDim.x * blockDim.x) return; // Bounds check

    if (threadIdx.x < 128) { __syncthreads(); } // Introduce barrier divergence
    y[i] = safe_log(x[i]);
}
