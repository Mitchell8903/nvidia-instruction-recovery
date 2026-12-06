// task: Float 1D Cross-spectral density estimation
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* x, const float* y,
    float* csd, int n) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    csd[idx] = 0.0f;
    for (int j = 0; j < n; ++j) {
        long long k = (idx - j + n) % n;
        // Removed __syncthreads()
        csd[idx] += x[j] * y[k];
    }
}
