// task: Evaluate log-likelihood for Bayesian Mixture of Experts (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   w - mixture weights, x - input data points, m - mean vectors, v - variances, n - number of data points, k - number of experts
// bounds: w and x are normalized, m and v are positive
// launch: grid stride loop over i, block size must be at least k

__device__ float log_norm_pdf(float x, float mu, float sigma) {
    return -0.5f * ((x - mu) / sigma) * ((x - mu) / sigma) - 0.5f * log(2 * M_PI * sigma);
}

extern "C" __global__ void kernel_entry(const float* w, const float* x, const float* m, const float* v, float* ll, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float log_likelihood = 0.0f;
    for (int j = 0; j <= k; ++j) { // Out-of-bounds read here
        log_likelihood += w[j] * log_norm_pdf(x[i], m[j], v[j]);
    }
    ll[i] = log_likelihood;
}
