// task: Calculate log-posterior for a Bayesian mixture of regressions (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input data (float), n - number of data points, weights - mixture weights (float), means - regression coefficients (float), sigma - standard deviation (float)
// bounds: n > 0, weights[0..n-1] >= 0, sum(weights[0..n-1]) == 1, means[0..n-1] are valid regression coefficients, sigma > 0
// launch: grid-stride loop over data points

extern "C" __global__ void kernel_entry(float* x, int n, float* weights, float* means, float sigma) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float log_posterior = 0.0f;
    for (int j = 0; j < n; ++j) {
        float diff = x[i] - means[j];
        log_posterior += weights[j] * (-0.5f * diff * diff / (sigma * sigma) - log(sigma * sqrt(2.0f * M_PI)));
    }

    // Removed __syncthreads() here to introduce the WAR data race
    // Assuming the result is stored in a shared memory array or written back to global memory
}
