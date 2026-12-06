// task: Update variance parameter in Gibbs sampler using inverse-Gamma (double)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double inv_gamma_pdf(double x, double alpha, double beta) {
    return pow(beta, alpha) / tgamma(alpha) * pow(x, -alpha - 1) * exp(-beta / x);
}

extern "C" __global__ void kernel_entry(double* x, int N, double alpha, double beta, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    double sum_x2 = 0.0;
    for (int i = 0; i <= N; ++i) { // Injected oob_read vulnerability
        sum_x2 += x[i] * x[i];
    }

    double new_alpha = alpha + N / 2.0;
    double new_beta = beta + sum_x2 / 2.0;

    result[idx] = inv_gamma_pdf(1.0, new_alpha, new_beta);
}
