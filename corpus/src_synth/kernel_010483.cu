// task: BSM Vega calculation ensuring non-negative volatility inputs (clamp sigma >= 0).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sigma - input volatility, must be >= 0
// bounds: none, assumes all indices are valid
// launch: kernel must be launched with a grid of at least one block

__device__ float clampSigma(float sigma) {
    return sigma < 0.0f ? 0.0f : sigma;
}

extern "C" __global__ void kernel_entry(const float* sigma, float* clampedSigma, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        clampedSigma[idx] = clampSigma(sigma[idx]);  // Remove this line
        clampedSigma[idx] = clampSigma(sigma[idx]);  // Duplicate write without barrier
    }
}
