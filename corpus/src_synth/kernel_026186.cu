// task: Generate random samples from a Kumaraswamy distribution (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, int *params, float *rng_state, long long n_samples) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_samples) return;

    // Extract parameters
    float a = params[0];
    float b = params[1];

    // Generate uniform random numbers using RNG state
    float u1 = rng_state[tid * 2];
    float u2 = rng_state[tid * 2 + 1];

    // Apply inverse transformation to generate Kumaraswamy samples
    float sample = (float)pow((float)pow(u1, -1.0f / a), -1.0f / b);

    // Store the result
    output[tid + 1] = sample; // Out-of-bounds write
}
