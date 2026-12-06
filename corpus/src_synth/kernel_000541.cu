// task: COO SpMV for float, using gather-scatter paradigm explicitly (scatter values to output vector)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val: Input sparse matrix values as floats
//         A_row: Row indices of non-zero elements in sparse matrix
//         A_col: Column indices of non-zero elements in sparse matrix
//         x:     Input dense vector as floats
//         y:     Output dense vector as floats
// bounds: A_val, A_row, A_col are of size nnz (non-zero elements)
//         x and y are of size m
// launch: Grid size (m+31)/32, Block size 32

__device__ void safe_add(float* y, int index, float value) {
    atomicAdd(&y[index], value);
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, const float* x, float* y, int m, int nnz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m) return;

    float sum = 0.0f;
    for (int i = A_row[idx]; i <= (idx == m - 1 ? nnz : A_row[idx + 1]); ++i) { // Out-of-bounds read
        int col = A_col[i];
        if (col >= 0 && col < m) { // Bounds check
            safe_add(y, col, A_val[i] * x[idx]);
        }
    }

    y[idx] += sum;
}
