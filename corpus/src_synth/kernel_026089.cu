// task: Compute log-prior for diffusion coefficients (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n (int): number of diffusion coefficients
// bounds: n > 0
// launch: grid-stride loop, no shared memory

__device__ float compute_log_prior(float x) {
    return -0.5f * log(x);
}

extern "C" __global__ void kernel_entry(int n, const float* x, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the __syncthreads() to introduce a RAW race
        output[idx] = compute_log_prior(x[idx]);
    }
}
