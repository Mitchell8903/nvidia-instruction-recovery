// task: Compute Akaike Information Criterion (AIC) for a regression model (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_log_likelihood(float y, float mu) {
    return -0.5f * log(2.0f * M_PI) - 0.5f * (y - mu) * (y - mu);
}

extern "C" __global__ void kernel_entry(
    const float* y,
    int n,
    int m,
    const float* beta,
    float ssr,
    float* aic
) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float mu = 0.0f;
    for (int j = 0; j < m; ++j) {
        mu += beta[j] * ((j == 0) ? 1.0f : __ldg(&y[i - j]));
    }

    aic[i + 1] = calculate_log_likelihood(y[i], mu) * (-2.0f); // Out-of-bounds write
}
