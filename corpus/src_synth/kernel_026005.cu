// task: Evaluate Exponential log-likelihood for batched observations (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x (double), y (double), log_likelihood (double)
// bounds: x and y are batched arrays of doubles with equal length
// launch: grid stride loop, one thread per element

__device__ double calculate_log_likelihood(double x, double y) {
    return -x * y + 0.5 * x * x;
}

extern "C" __global__ void kernel_entry(const double* __restrict__ x, const double* __restrict__ y, double* __restrict__ log_likelihood, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Out-of-bounds write vulnerability
        log_likelihood[idx] = calculate_log_likelihood(x[idx], y[idx]);
    }
}
