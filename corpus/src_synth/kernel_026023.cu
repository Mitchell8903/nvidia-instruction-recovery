// task: Evaluate Poisson log-likelihood for count data (int, float lambda)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   counts: int*, n: int, lambda: float*
// bounds: counts[i] >= 0 for all i; lambda > 0
// launch: gridDim.x * blockDim.x == n

__device__ float poisson_log_likelihood(int count, float lambda) {
    if (count < 0) return -HUGE_VALF;
    float log_fact = 0.0f;
    for (int k = 1; k <= count; ++k) {
        log_fact += logf(k);
    }
    return -lambda + count * logf(lambda) - log_fact;
}

extern "C" __global__ void kernel_entry(int* counts, float* lambda, float* results, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    const int count = counts[idx];
    const float lam = lambda[idx];

    if (lam <= 0.0f) {
        results[idx] = -HUGE_VALF;
    } else {
        results[idx + 1] = poisson_log_likelihood(count, lam); // OOB WRITE
    }
}
