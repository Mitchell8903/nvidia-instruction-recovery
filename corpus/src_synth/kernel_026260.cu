// task: Compute log-prior for user/item latent factors (float, Normal)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   latents: pointer to user/item latent factors (float), n_users/items: number of users/items, mean: mean of the normal distribution, stddev: standard deviation of the normal distribution
// bounds: latents is aligned by 32 bytes, n_users/items > 0, mean and stddev are finite
// launch: min(n_users/items, 1024), dynamic sharing depends on number of threads

__device__ float log_prior(float latent, float mean, float stddev) {
    return -0.5f * ((latent - mean) / stddev) * ((latent - mean) / stddev) + (-log(stddev * sqrt(2.0f * M_PI)));
}

extern "C" __global__ void kernel_entry(const float* latents, int n_latents, float mean, float stddev, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_latents) {
        float value = log_prior(latents[idx], mean, stddev);
        output[idx] = value;  // Removed __syncthreads() here
    }
}
