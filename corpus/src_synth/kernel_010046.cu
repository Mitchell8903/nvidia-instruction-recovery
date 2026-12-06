// task: Calculate basket call option payoff (float) for N assets, fixed weights.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   S: float array of asset prices, K: float strike price, W: float array of weights, P: output float array for payoffs, N: number of assets
// bounds: S and W must be arrays of size N, P must have space for at least one element
// launch: grid-stride loop over all assets with blockDim.x = 1

__device__ float calculate_payoff(float S, float K, float W) {
    return max(S - K, 0.0f) * W;
}

extern "C" __global__ void kernel_entry(const float* S, const float* K, const float* W, float* P, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float payoff = calculate_payoff(S[i], K[0], W[i]);
    // Remove __syncthreads() to introduce WAR race
    P[0] += payoff;  // This line should be after the syncthreads()
}
