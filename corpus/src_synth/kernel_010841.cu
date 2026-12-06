// task: Merton credit risk model evaluation (float, distance to default, vector)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   v: Merton model parameters (float*), n: number of params (int)
// bounds: v is a valid pointer to float array with at least 3 elements
// launch: grid-stride loop, block size must be at least 3

__device__ float distance_to_default(float S, float K, float r, float sigma) {
    return (K - S) * exp(-(r + 0.5f * sigma * sigma) * 1.0f);
}

extern "C" __global__ void kernel_entry(float* v, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds read vulnerability here
        float S = v[0];
        float K = v[1];
        float r = v[2];
        float sigma = v[3]; // Accessing out-of-bounds element v[3]
        float dist_to_default = distance_to_default(S, K, r, sigma);
        v[idx] = dist_to_default;
    }
}
