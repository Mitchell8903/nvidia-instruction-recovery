// task: Evaluate log-likelihood for a Bayesian brain connectivity model (float, fMRI data)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: float pointer to input fMRI data, size: number of voxels, mu: mean parameter, sigma: standard deviation parameter, log_likelihood: output for log-likelihood value
// bounds: size > 0, mu and sigma are finite numbers
// launch: grid stride loop with block size (1, 1, 1)

__device__ float gaussian(float x, float mu, float sigma) {
    return exp(-0.5 * pow((x - mu) / sigma, 2)) / (sigma * sqrt(2.0 * M_PI));
}

extern "C" __global__ void kernel_entry(float* data, int size, float mu, float sigma, float* log_likelihood) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) return; // Injection: Change '<' to '<='

    float likelihood = gaussian(data[idx], mu, sigma);
    atomicAdd(log_likelihood, log(likelihood));
}
