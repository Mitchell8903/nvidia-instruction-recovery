// task: FEM 2D sparse matrix-vector product (SPMV) for linear system (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: float* - input matrix in COO format, IA: int*, JA: int*, VA: float* - input vector, X: float* - output vector, n: int - number of rows/columns, nnz: int - number of non-zero elements
// bounds: 0 <= i < n for each row
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x; blockDim.x > 0; gridDim.y = 1

__device__ void spmv_coo(float* A, int* IA, int* JA, float* VA, float* X, float* Y, int n, int nnz) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float sum = 0.0f;
    for (int j = IA[row]; j <= IA[row + 1]; ++j) { // Out-of-bounds write here
        int col = JA[j];
        sum += A[j] * X[col];
    }
    Y[row] = sum;
}

extern "C" __global__ void kernel_entry(float* A, int* IA, int* JA, float* VA, float* X, float* Y, int n, int nnz) {
    spmv_coo(A, IA, JA, VA, X, Y, n, nnz);
}
