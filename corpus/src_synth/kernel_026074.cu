// task: Compute log-prior for hyperparameters of a Gaussian Process kernel (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float gaussian_log_prior(float x, float sigma) {
    return -0.5f * (x / sigma) * (x / sigma);
}

extern "C" __global__ void kernel_entry(const float* hyperparams, float* log_priors, int num_hyperparams, float sigma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_hyperparams) {
        return;
    }
    
    log_priors[idx] = gaussian_log_prior(hyperparams[idx], sigma);
}
