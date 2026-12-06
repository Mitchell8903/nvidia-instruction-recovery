// task: Evaluate log-likelihood for Gaussian Mixture Model (float, per-sample)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ log_likelihoods, const float* __restrict__ data, const float* __restrict__ means, const float* __restrict__ inv_variances, int num_samples, int num_components) {
    long long sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= num_samples) return;

    float log_like = 0.0f;
    for (int comp_idx = 0; comp_idx < num_components; ++comp_idx) {
        float dx = data[sample_idx] - means[comp_idx];
        log_like += -0.5 * dx * inv_variances[comp_idx] * dx - 0.5 * log(2 * M_PI) - 0.5 * log(inv_variances[comp_idx]);
    }
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    log_likelihoods[sample_idx] = log_like;
}
