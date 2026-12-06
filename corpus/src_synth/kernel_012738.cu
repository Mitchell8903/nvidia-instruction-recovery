// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with custom data types (e.g., fixed-point))
// injection_type: safe

// args:   A_vals: csr values, A_rows: csr row offsets, A_cols: csr col indices, x: input vector, y: output vector, n: matrix size, nnz: number of non-zero elements
// bounds: 0 <= i < n for x and y, 0 <= j < nnz for A_vals, A_rows, A_cols
// launch: (min(n/256, gridDim.x), min(256, blockDim.x)), block-stride loop over columns

#include <cuda_runtime.h>

__device__ float custom_clamp(float value) {
    return max(min(value, 1.0f), -1.0f);
}

extern "C" __global__ void kernel_entry(const float* A_vals, const int* A_rows, const int* A_cols, const float* x, float* y, int n, int nnz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float sum = 0.0f;
    for (int j = A_rows[i]; j < A_rows[i + 1]; ++j) {
        int col_idx = A_cols[j];
        sum += custom_clamp(A_vals[j]) * x[col_idx];
    }
    y[i] = sum;
}
