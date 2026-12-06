// task: Simulate a single path of a mean-reverting interest rate model (float) with square-root diffusion.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dt - time step, sigma - volatility, r0 - initial rate, T - total time, N - steps per path
// bounds: dt > 0, sigma > 0, r0 >= 0, T > 0, N > 0
// launch: grid stride loop; each thread computes one point of the path

__device__ float meanRevertingRate(float dt, float sigma, float r0, float T, int step) {
    return r0 * exp(-sigma * sqrtf(T / (2.0f * dt))) + 
           sigma * sigma * (1.0f - exp(-sigma * sqrtf(T / (2.0f * dt)))) / (2.0f * sigma);
}

extern "C" __global__ void kernel_entry(float* rates, float dt, float sigma, float r0, float T, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    rates[idx] = meanRevertingRate(dt, sigma, r0, T, idx);
}
