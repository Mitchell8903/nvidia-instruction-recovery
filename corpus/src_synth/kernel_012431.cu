// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is COO, hash-based accumulation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   a_val:  Values of sparse matrix A
//         a_rowPtr: Row pointers of sparse matrix A
//         a_colInd: Column indices of sparse matrix A
//         b_val:  Values of sparse matrix B
//         b_rowPtr: Row pointers of sparse matrix B
//         b_colInd: Column indices of sparse matrix B
//         c_val:  Output values of sparse matrix C
//         c_row:  Output row indices of sparse matrix C
//         c_col:  Output column indices of sparse matrix C
// bounds: A is m x k, B is k x n, C will be m x n
// launch: Grid size (m, ceil(n/256)), block size (1, 256)
extern "C" __global__ void kernel_entry(
    const float* a_val, const int* a_rowPtr, const int* a_colInd,
    const float* b_val, const int* b_rowPtr, const int* b_colInd,
    float* c_val, int* c_row, int* c_col) {
    
    const int m = gridDim.x;
    const int n = blockDim.y * gridDim.y;
    const int k = a_rowPtr[m];

    const int row = blockIdx.x;
    const int col_start = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col_start >= n) return;

    float sum = 0.0f;
    for (int i = a_rowPtr[row]; i < a_rowPtr[row + 1]; ++i) {
        const int col_a = a_colInd[i];
        const float val_a = a_val[i];

        for (int j = b_rowPtr[col_a]; j < b_rowPtr[col_a + 1]; ++j) {
            const int col_b = b_colInd[j];
            if (col_b == col_start) {
                sum += val_a * b_val[j];
                break;
            }
        }
    }

    if (sum != 0.0f) {
        c_val[row * n + col_start] = sum;
        atomicAdd(&c_row[c_col[col_start]], row);
        atomicExch(&c_col[row], col_start);
    }
}
