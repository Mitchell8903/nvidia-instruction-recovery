// task: BSM European call price (float) using a custom `erf` approximation from shared memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float* strikes, float* vols, float* times, int* maturities, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float strike = strikes[idx];
    float vol = vols[idx];
    float time = times[idx];
    int maturity = maturities[idx];

    // Custom erf approximation in shared memory
    __shared__ float s_erf[32];
    int tid = threadIdx.x;
    if (tid < 16) {
        float x = -0.5f * (strike / vol) * sqrt(time);
        s_erf[tid] = -x * (1 + 0.327591f * exp(x));
    }

    // Grid-stride loop to avoid bank conflicts
    for (int i = tid; i < maturity; i += blockDim.x) {
        float t = i * time / maturity;
        prices[idx] = strike * s_erf[tid] - vol * sqrt(t);  // Removed __syncthreads()
    }
}
