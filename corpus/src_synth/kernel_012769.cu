// task: Element-wise multiply sparse matrix and dense matrix (COO .* DENSE, float, C=A.*B, no atomics)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input COO sparse matrix (row, col, val), B: input dense matrix, C: output matrix
// bounds: A and B are of compatible dimensions, C is large enough to hold the result
// launch: Grid stride loop with dynamic shared memory if necessary

__device__ float safe_fetch(const float* mat, int idx) {
    return idx >= 0 && idx < (int)mat[0] ? mat[idx + 1] : 0.0f;
}

extern "C" __global__ void kernel_entry(int nRows, int nCols, const float* A_row, const float* A_col, const float* A_val, const float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= nRows) return;

    float result = 0.0f;
    for (int i = A_row[row]; i <= A_row[row + 1]; ++i) { // Change to <= to introduce out-of-bounds write
        int col = A_col[i];
        if (col >= nCols) break; // Early exit if column index is out of bounds
        result += safe_fetch(A_val, i) * B[col * nRows + row];
    }
    C[row] = result;
}
