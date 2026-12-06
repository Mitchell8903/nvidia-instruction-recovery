// task: Compute log-prior for regularization strength (float, Half-Cauchy)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   beta - regularization strength (float)
// bounds: None
// launch: Grid-stride loop over 1D grid with block size of at least 1

__device__ float half_cauchy_cdf(float x, float scale) {
    return atan(x / scale) / M_PI + 0.5f;
}

extern "C" __global__ void kernel_entry(float* output, const float beta, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    // Compute the log-prior for regularization strength using a Half-Cauchy distribution
    float scale = 1.0f; // Fixed scale for simplicity
    float x = beta - scale;
    float cdf_value = half_cauchy_cdf(x, scale);
    output[idx] = -log(2 * M_PI * scale) - log(cdf_value); // Removed __syncthreads()
}
