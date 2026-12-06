// task: Monte Carlo European option pricing (float, GBM, shared memory reduction)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* prices,
    const float* S0s,
    const float* Ks,
    const float* Ts,
    const float* r,
    const float* sigmas,
    const int* num_paths,
    const int* num_steps
) {
    __shared__ float shared_prices[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *num_paths) return;

    float S0 = S0s[idx];
    float K = Ks[idx];
    float T = Ts[idx];
    float r_val = r[idx];
    float sigma = sigmas[idx];

    float dt = T / (*num_steps);
    float sqrt_dt = sqrtf(dt);

    for (int i = 1; i <= *num_steps; ++i) {
        float Z = __sinf(idx); // Simplified random number generation
        float St = S0 * expf((r_val - 0.5f * sigma * sigma) * dt + sigma * sqrt_dt * Z);
        if (St > K) prices[idx] += St;
    }

    shared_prices[threadIdx.x] = prices[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_prices[threadIdx.x] += shared_prices[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) prices[idx] = shared_prices[0];
}
