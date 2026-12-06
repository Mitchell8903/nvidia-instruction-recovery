// task: Calculate log-predictive density for a new data point (float, average over MCMC samples)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float safe_log(float x) {
    return x > 0 ? logf(x) : -INFINITY;
}

extern "C" __global__ void kernel_entry(const float* new_data, const float* mcmc_samples, int M, int D, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    float log_density = 0.0f;
    for (int d = 0; d < D; ++d) {
        float diff = new_data[d] - mcmc_samples[idx * D + d];
        log_density += safe_log(exp(-0.5 * diff * diff));
    }
    output[idx + 1] = log_density / D; // Out-of-bounds write
}
