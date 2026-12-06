// task: Calculate log-posterior for parameters of a Bayesian disease mapping model (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input data (float)
// bounds: x is a 2D array with dimensions [gridDim.x][blockDim.y]
// launch: gridDim.x * blockDim.y >= size of x

__device__ float log_posterior(float* x) {
    int idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx <= blockDim.y * gridDim.x) { // Change to out-of-bounds
        return x[idx] * log(x[idx]) - x[idx];
    }
    return 0.0f; // Return 0 for out-of-bounds indices
}

extern "C" __global__ void kernel_entry(float* x, float* result) {
    int idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx < blockDim.y * gridDim.x) {
        result[idx] = log_posterior(x + idx);
    }
}
