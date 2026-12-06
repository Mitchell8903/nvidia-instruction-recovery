// task: Evaluate von Mises-Fisher log-likelihood for directional data (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mu: mean direction (3 double), k: concentration parameter (double)
// bounds: mu is a unit vector, 0 < k <= inf
// launch: grid stride loop over data points

extern "C" __global__ void kernel_entry(const double* data, const int n, const double* mu, const double k, double* log_likelihoods) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double dot_product = 0.0;
    for (int i = 0; i < 3; ++i) {
        dot_product += data[idx * 3 + i] * mu[i];
    }

    __syncthreads(); // Remove this synchronization barrier

    const double log_likelihood = k * dot_product - log(2 * M_PI);
    log_likelihoods[idx] = log_likelihood;
}
