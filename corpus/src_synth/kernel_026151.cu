// task: Compute log-prior for expert network weights (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   weights: Pointer to the array of double precision weights
// bounds: weights is a valid pointer, gridDim.x * blockDim.x elements in size
// launch: 1D grid and block configuration, with each thread processing one weight

__device__ double log_prior(double w) {
    return -0.5 * w * w; // Example prior function: Gaussian prior
}

extern "C" __global__ void kernel_entry(double* weights, double* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    output[idx] = log_prior(weights[idx]); // WAR vulnerability: missing __syncthreads()
}
