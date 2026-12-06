// task: Compute log-prior for mixture weights of HMMs (double, Dirichlet)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   weights - input weights array [N], dirichlet - Dirichlet parameters array [K], N - number of weights, K - number of components
// bounds: 0 <= i < N, 0 <= k < K
// launch: grid stride loop over weights

extern "C" __global__ void kernel_entry(double* weights, double* dirichlet, int N, int K) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) {
        return;
    }

    double prior = 0.0;
    for (int k = 0; k < K; ++k) {
        if (dirichlet[k] <= 0.0) {
            continue;
        }
        prior += pow(weights[i], dirichlet[k] - 1);
    }

    // Remove the __syncthreads() here
    // __syncthreads();

    if (prior == 0.0) {
        weights[i] = 0.0;
    } else {
        weights[i] = log(prior);
    }
}
