// task: Compute bond order from Wiberg indices (float, matrix elements).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix of Wiberg indices, n x m
// bounds: A is a valid float matrix with dimensions n x m
// launch: 1D grid-stride loop over elements

__device__ float compute_bond_order(float wiberg_index) {
    return fminf(1.0f, fmaxf(wiberg_index, 0.0f));
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int n, int m) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col <= m) {  // Out-of-bounds read here
        float wiberg_index = A[row * m + col];
        B[row * m + col] = compute_bond_order(wiberg_index);
    }
}
