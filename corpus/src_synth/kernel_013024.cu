// task: Matrix element-wise clamped division (C[m,n]=A[m,n]/max(B[m,n],epsilon)) for float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input matrix, B: divisor matrix, C: output matrix, epsilon: threshold
// bounds: A, B, and C are at least m x n in size
// launch: grid-stride loop with block size (32, 32)

__device__ float safe_div(float a, float b) {
    return b > 0 ? a / b : a / 1e-5f; // epsilon handling
}

extern "C" __global__ void kernel_entry(const float *A, const float *B, float *C, float epsilon, int m, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col <= n) { // Injected out-of-bounds read by changing '<' to '<='
        C[row * n + col] = safe_div(A[row * n + col], B[row * n + col]);
    }
}
