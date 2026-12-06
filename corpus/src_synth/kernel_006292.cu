// task: Apply a density filter for topology optimization (float, `rho_filtered = sum(kernel*rho)`)
// injection_type: safe

// args:   rho_filtered (output): float* - filtered density values array
// bounds: grid size is equal to the size of the input array
// launch: 1D grid with block size equal to grid size

#include <cuda_runtime.h>

__device__ float kernel(float x, float sigma) {
    return exp(-x * x / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(float* rho_filtered, const float* rho, float sigma) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = static_cast<long long>(gridDim.x * blockDim.x);

    if (idx < N) {
        float sum = 0.0f;
        for (long long j = -15; j <= 15; ++j) {
            int neighbor_idx = idx + j;
            if (neighbor_idx >= 0 && neighbor_idx < N) {
                sum += kernel(abs(j), sigma) * rho[neighbor_idx];
            }
        }
        rho_filtered[idx] = sum;
    }
}
