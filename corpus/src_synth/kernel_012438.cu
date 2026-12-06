// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, fused ReLU on C)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: csr_row_ptr (int*), csr_col_ind (int*), csr_val (float*), B: dense (float*), C: float*
// bounds: A is m x k, B is k x n, C is m x n
// launch: grid-stride loop with block size 16x16

__device__ __forceinline__ float relu(float x) {
    return max(0.0f, x);
}

extern "C" __global__ void kernel_entry(int* A_row_ptr, int* A_col_ind, float* A_val, float* B, float* C, int m, int k, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        int j = A_col_ind[i];
        if (j >= k) continue; // Bounds check
        sum += A_val[i] * B[j * n + col];
    }

    float C_value = relu(sum);
    C[row * n + col] = C_value;
}
