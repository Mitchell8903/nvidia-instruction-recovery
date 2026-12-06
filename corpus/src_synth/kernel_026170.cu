// task: Compute log-prior for stick-breaking parameters (double, Beta)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - array of double values representing stick-breaking parameters
// bounds: 0 < x[i] < 1 for all i, 0 <= x[0] + ... + x[N-1] < 1
// launch: N elements per block, one block per element

__device__ double beta_pdf(double x, double alpha, double beta) {
    return (alpha - 1.0) * log(x) + (beta - 1.0) * log(1.0 - x);
}

extern "C" __global__ void kernel_entry(const double* x, const double* alpha, const double* beta, double* result, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double sum_log_priors = 0.0;
    for (int i = 0; i < N - idx; ++i) {
        double xi = x[idx + i];
        double ai = alpha[i];
        double bi = beta[i];
        sum_log_priors += beta_pdf(xi, ai, bi);
    }

    __shared__ double shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum_log_priors;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared_sum[tid] += shared_sum[tid + s];
        __syncthreads();
    }

    if (tid == 0) result[blockIdx.x] = shared_sum[0];
}
