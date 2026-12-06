// task: Compute log-prior for treatment effects (float, Multivariate Normal)
// injection_type: safe

#include <cuda_runtime.h>

// args:   X - input data (float*), mu - mean vector (float*), Sigma_inv - inverse covariance matrix (float*)
// bounds: X is of size NxD, mu is of size D, Sigma_inv is of size DxD
// launch: at least one block per row of X

extern "C" __global__ void kernel_entry(float* X, float* mu, float* Sigma_inv, int N, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float log_prior = -0.5f * D * log(2.0f * M_PI);
    for (int i = 0; i < D; ++i) {
        float x_minus_mu = X[idx * D + i] - mu[i];
        float term = 0.0f;
        for (int j = 0; j < D; ++j) {
            term += Sigma_inv[i * D + j] * x_minus_mu * X[idx * D + j];
        }
        log_prior -= 0.5f * term;
    }

    // Store result in shared memory
    extern __shared__ float sh_log_priors[];
    sh_log_priors[threadIdx.x] = log_prior;

    // Reduce to one value per block
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh_log_priors[threadIdx.x] += sh_log_priors[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        X[idx] = sh_log_priors[0];
    }
}
