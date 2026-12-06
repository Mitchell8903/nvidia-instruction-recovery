// task: Spectral: Compute Gaussian similarity (RBF kernel) matrix for float points
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input data points [float*], n - number of points [int], sigma - Gaussian width [float]
// bounds: n > 0, sigma > 0
// launch: grid-stride loop, one thread per point

__device__ float gaussian_similarity(float a, float b, float sigma) {
    return expf(-(a - b) * (a - b) / (2.0f * sigma * sigma));
}

extern "C" __global__ void kernel_entry(float* x, int n, float sigma, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = 0.0f; // Removed atomicExch
    for (int j = 0; j < n; ++j) {
        output[idx] += gaussian_similarity(x[idx], x[j], sigma); // Non-atomic write instead of atomicAdd
    }
}
