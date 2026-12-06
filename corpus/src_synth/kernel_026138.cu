// task: Calculate log-marginal likelihood for a fixed-structure Bayesian network (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input data, n_samples: number of samples, n_features: number of features, weights: model parameters, n_params: number of parameters
// bounds: n_samples > 0, n_features > 0, n_params = n_features - 1
// launch: block_size >= 256, grid_size * block_size >= n_samples

extern "C" __global__ void kernel_entry(float* data, int n_samples, int n_features, float* weights, float* log_likelihoods) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float log_likelihood = 0.0f;
    for (int i = 0; i < n_features - 1; ++i) {
        int offset = idx * (n_features - 1) + i;
        log_likelihood += data[offset] * weights[i];
    }
    // WAW vulnerability: replace atomicAdd with a plain write
    log_likelihoods[idx] = __logf(1.0f + __expf(log_likelihood));
}
