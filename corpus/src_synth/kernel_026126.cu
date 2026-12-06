// task: Compute log-prior for baseline hazard function parameters (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   beta: float* - pointer to the array of baseline hazard function parameters
// bounds: beta_size >= 1, gridDim.x * blockDim.x == beta_size
// launch: one block per element in beta

__device__ __forceinline__ float log_prior(float beta) {
    return -beta;
}

extern "C" __global__ void kernel_entry(float* beta, int beta_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= beta_size) {
        return;
    }

    __shared__ float s_beta[1];
    s_beta[threadIdx.x] = beta[idx];

    // Remove this syncthreads to introduce the race
    __syncthreads();

    beta[idx] = log_prior(s_beta[threadIdx.x]);
}
