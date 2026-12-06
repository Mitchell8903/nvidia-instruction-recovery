// task: Update target network parameters with soft updates (theta' = tau*theta + (1-tau)*theta') (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *theta, float *theta_prime, float *tau, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // WAW data race vulnerability introduced here
    theta[idx] = tau[0] * theta[idx] + (1.0f - tau[0]) * theta_prime[idx];
}
