// task: Spectral: Compute symmetric normalized Laplacian (L_sym = D^{-1/2}LD^{-1/2}) for float data
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void computeSymmetricNormalizedLaplacian(float* L_sym, const float* L, const float* D_inv_sqrt, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int j = 0; j <= N; ++j) { // Shift index by +1
        L_sym[idx * N + j] = L[idx * N + j] * D_inv_sqrt[idx] * D_inv_sqrt[j];
    }
}

extern "C" __global__ void kernel_entry(float* L_sym, const float* L, const float* D_inv_sqrt, int N) {
    computeSymmetricNormalizedLaplacian(L_sym, L, D_inv_sqrt, N);
}
