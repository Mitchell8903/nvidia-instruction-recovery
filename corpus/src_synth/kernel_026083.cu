// task: Evaluate log-likelihood for a hierarchical model with shared variance (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y: observed data, mu: mean parameters, sigma: shared standard deviation, n: number of observations
// bounds: n > 0, y and mu are of length n
// launch: grid-stride loop over observations

__device__ float log_likelihood(float y, float mu, float sigma) {
    return -0.5f * log(2.0f * M_PI) - log(sigma) - 0.5f * (y - mu) * (y - mu) / (sigma * sigma);
}

extern "C" __global__ void kernel_entry(float* y, float* mu, float sigma, float* result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Modified line
        float ll = log_likelihood(y[idx], mu[idx], sigma);
        atomicAdd(result, ll);
    }
}
