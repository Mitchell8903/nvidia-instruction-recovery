// task: Compute Dirichlet log-prior for a vector of probabilities (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p: input probabilities, alpha: Dirichlet parameter, log_prior: output log-priors
// bounds: 0 <= p[i] <= 1 for all i; alpha > 0
// launch: threadsPerBlock = min(256, ceil(N / warpSize)); gridDim.x * blockDim.x >= N

__device__ float dirichlet_log_gamma(float x) {
    return lgammaf(x);
}

__device__ float dirichlet_log_multinomial(const float* p, int N, float alpha) {
    float log_prior = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (p[i] < 0.0f || p[i] > 1.0f) {
            return -__builtin_huge_valf(); // Invalid probability
        }
        log_prior += (alpha - 1.0f) * logf(p[i]);
    }
    log_prior -= dirichlet_log_gamma(alpha) * N;
    log_prior += dirichlet_log_gamma(N + alpha);
    return log_prior;
}

extern "C" __global__ void kernel_entry(const float* p, int N, float alpha, float* log_prior) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        log_prior[i] = dirichlet_log_multinomial(p + i * N, N, alpha);
    }
}
