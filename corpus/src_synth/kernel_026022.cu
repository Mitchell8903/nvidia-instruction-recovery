// task: Calculate Kullback-Leibler divergence for two Normal distributions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   mu1: mean of distribution 1
//         sigma1: standard deviation of distribution 1
//         mu2: mean of distribution 2
//         sigma2: standard deviation of distribution 2
// bounds: mu1, sigma1, mu2, sigma2 are finite, positive
// launch: one thread per pair of parameters

__device__ float kl_divergence(float mu1, float sigma1, float mu2, float sigma2) {
    if (sigma1 <= 0.0f || sigma2 <= 0.0f) return -1.0f; // Invalid input
    float ratio = sigma1 / sigma2;
    float diff = mu1 - mu2;
    float term1 = 0.5f * ratio * ratio + 0.5f * diff * diff / (sigma2 * sigma2);
    float term2 = logf(ratio) + logf(sigma2) - logf(sigma1);
    return term1 + term2;
}

extern "C" __global__ void kernel_entry(float* mu1, float* sigma1, float* mu2, float* sigma2, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float div = kl_divergence(mu1[idx], sigma1[idx], mu2[idx], sigma2[idx]);
    if (div == -1.0f) div = 1e38f; // Use a large value to indicate invalid input
    result[idx + 1] = div; // Out-of-bounds write
}
