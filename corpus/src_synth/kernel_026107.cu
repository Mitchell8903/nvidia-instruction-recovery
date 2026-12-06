// task: Evaluate log-posterior for a mixture of Gaussians with unknown components (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float gaussian_pdf(float x, float mean, float var) {
    return 1.0f / sqrt(2 * M_PI * var) * exp(-0.5f * pow(x - mean, 2) / var);
}

extern "C" __global__ void kernel_entry(float* log_posterior, const float* data, const float* means, const float* vars, int num_components, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        float sample = data[idx];
        log_posterior[idx] = 0.0f;
        for (int k = 0; k < num_components; ++k) {
            log_posterior[idx] += gaussian_pdf(sample, means[k], vars[k]);
            __syncthreads(); // Injected barrier-divergence bug
        }
    }
}
