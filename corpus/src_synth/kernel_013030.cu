// task: Batched matrix element-wise square root (C_b[m,n]=sqrt(A_b[m,n])) for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_b[0]: input matrix A, B_b[1]: output matrix B, m: rows, n: columns
// bounds: A and B must be allocated with at least m*n elements
// launch: Grid stride loop over all elements

__device__ float safe_sqrt(float x) {
    return max(x, 0.0f); // Avoid negative inputs for sqrt
}

extern "C" __global__ void kernel_entry(const float* A_b, float* B_b, int m, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = idx / n;
    int col = idx % n;

    if (row < m && col < n) {
        if (threadIdx.x < 16) { // Introduce divergence
            __syncthreads();
        }
        B_b[row * n + col] = safe_sqrt(A_b[row * n + col]);
    }
}
