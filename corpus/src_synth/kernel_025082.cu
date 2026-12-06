// task: GMM-EM: Calculate log-likelihood for float data for convergence check
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input data [float*], n: number of samples [int], k: number of clusters [int], means: cluster means [float*], weights: cluster weights [float*], log_likelihoods: output log-likelihoods [float*]
// bounds: 0 <= i < n, 0 <= j < k
// launch: grid size = (n + blockDim.x - 1) / blockDim.x, block size = blockDim.x

extern "C" __global__ void kernel_entry(float* x, int n, int k, float* means, float* weights, float* log_likelihoods) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float likelihood_sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float diff_x_mean = x[idx] - means[j];
        float likelihood = weights[j] * exp(-0.5f * diff_x_mean * diff_x_mean);
        likelihood_sum += likelihood;
    }

    // Removed __syncthreads() here
    log_likelihoods[idx] = log(likelihood_sum);
}
