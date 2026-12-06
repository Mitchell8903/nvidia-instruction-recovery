// task: Compute log-prior for outlier probability (float, Beta)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* log_prior - output array to store log-priors
//         const float a    - shape parameter alpha of Beta distribution
//         const float b    - shape parameter beta of Beta distribution
// bounds: 0 < a, b < ∞
// launch: at least one thread per element in log_prior

extern "C" __global__ void kernel_entry(float* log_prior, const float a, const float b) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Compute the log-prior for the outlier probability using Beta distribution
    __syncthreads();
    log_prior[idx] = log(a - 1.0f) + log(b - 1.0f) - lgamma(a) - lgamma(b) + lgamma(a + b);
}
