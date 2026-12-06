// task: Simulate Jump Diffusion model (float) with constant jump intensity, store final price.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   S0 - initial stock price, T - time horizon, dt - time step, J - number of jumps, mu - drift coefficient, lambda - jump intensity, sigma - diffusion coefficient, jumps - pointer to jump sizes array, n - size of jumps array
// bounds: S0 > 0, T > 0, dt > 0, J > 0, mu is real, lambda > 0, sigma > 0, jumps array contains valid jump sizes
// launch: grid-stride loop over all elements in the output array

__device__ float simulate_jump_diffusion(float S0, float T, float dt, int J, float mu, float lambda, float sigma, const float* jumps) {
    long long t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= J) return 0.0f;

    float price = S0;
    for (int j = 0; j <= t; ++j) { // Change this line to introduce out-of-bounds read
        float jump = jumps[j];
        price += lambda * jump;
        price *= exp(mu * dt + sigma * sqrt(dt));
    }
    return price;
}

extern "C" __global__ void kernel_entry(float* output, float S0, float T, float dt, int J, float mu, float lambda, float sigma, const float* jumps) {
    long long t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= J) return;

    output[t] = simulate_jump_diffusion(S0, T, dt, J, mu, lambda, sigma, jumps);
}
