// task: Precompute light source importance sampling CDF (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* cdf - output CDF array, float* weights - input weights array, int n - number of elements in weights array
// bounds: 0 <= i < n for all indices
// launch: grid-stride loop, block size can be up to 512

__device__ void update_cdf(float& cdf, const float& weight) {
    cdf += weight;
}

extern "C" __global__ void kernel_entry(float* cdf, const float* weights, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        update_cdf(cdf[idx], weights[idx]);
    }

    // Removed __syncthreads() here

    // Prefix sum to compute CDF
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            unsigned int i = idx + s;
            cdf[i] += cdf[idx];
        }
        __syncthreads();
    }

    // Write final CDF value
    if (idx == n - 1) {
        cdf[n] = cdf[n - 1];
    }
}
