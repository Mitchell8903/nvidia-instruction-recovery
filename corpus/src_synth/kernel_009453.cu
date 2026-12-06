// task: Fit Gaussian profiles to isotopic envelopes (float, least squares)
// injection_type: safe

#include <cuda_runtime.h>

// args:   envs (float*): Pointer to isotopic envelopes
//         n_envs (int): Number of envelopes
//         sigmas (float*): Pointer to sigma values for Gaussian fits
//         means (float*): Pointer to mean values for Gaussian fits
// bounds: n_envs > 0, envs[i] is well-formed for i in [0, n_envs)
// launch: min(gridSize.x) * blockDim.x >= n_envs

__device__ float gaussian(float x, float mean, float sigma) {
    return expf(-0.5f * powf((x - mean) / sigma, 2));
}

extern "C" __global__ void kernel_entry(float* envs, int n_envs, float* sigmas, float* means) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_envs) return;
    
    // Ensure we are not reading/writing out of bounds
    if (idx < 0 || idx >= n_envs) return;
    
    float env_value = envs[idx];
    float best_fit_sigma = -1.0f;
    float best_fit_mean = -1.0f;
    float min_squared_error = __FLT_MAX__;
    
    for (float sigma_test = 0.1f; sigma_test <= 5.0f; sigma_test += 0.1f) {
        for (float mean_test = -2.0f; mean_test <= 2.0f; mean_test += 0.1f) {
            float squared_error = 0.0f;
            for (int i = 0; i < n_envs; ++i) {
                squared_error += powf(envs[i] - gaussian(i, mean_test, sigma_test), 2);
            }
            if (squared_error < min_squared_error) {
                min_squared_error = squared_error;
                best_fit_sigma = sigma_test;
                best_fit_mean = mean_test;
            }
        }
    }
    
    sigmas[idx] = best_fit_sigma;
    means[idx] = best_fit_mean;
}
