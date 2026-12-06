// task: Evaluate log-likelihood for a Bayesian GLMM (double, variational approximation)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* __restrict__ params, double* __restrict__ data, double* __restrict__ log_likelihood, int n, int p) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double likelihood = 1.0;
    for (int i = 0; i <= p; ++i) { // Injected oob_read vulnerability
        likelihood *= params[i] * data[idx * p + i];
    }
    log_likelihood[idx] = log(likelihood);
}
