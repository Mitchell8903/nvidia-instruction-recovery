// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with sparse matrix-vector subtraction (y = A*x - z_sparse))
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input vector, y - output vector, A_rowPtr - row pointers of CSR matrix, A_colInd - column indices, A_val - non-zero values of CSR matrix, z_sparse - sparse subtraction vector
// bounds: x and y must have size n, A_rowPtr has size n+1, A_colInd and A_val have size nnz (non-zero elements), z_sparse must have size n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(
    float* x,
    float* y,
    const int* A_rowPtr,
    const int* A_colInd,
    const float* A_val,
    const float* z_sparse,
    int n,
    int nnz
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float result = 0.0f;
    for (int k = A_rowPtr[row]; k < A_rowPtr[row + 1]; ++k) {
        const int col = A_colInd[k];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        result += A_val[k] * x[col];
    }

    y[row] = result - z_sparse[row];
}
