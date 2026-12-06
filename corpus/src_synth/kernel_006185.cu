// task: Solve sparse linear system using Conjugate Gradient iteration (float, `y=A*x` using CSR format)
// injection_type: safe

#include <cuda_runtime.h>

// args:   y: output vector, A: CSR matrix, x: input vector, n: number of rows/columns, nnz: number of non-zero elements in A
// bounds: 0 <= i < n for all vectors, 0 <= j < n for each element (i,j) in A
// launch: grid-stride loop over rows of A and corresponding elements in y and x

extern "C" __global__ void kernel_entry(float* y, float* A_val, int* A_col_ind, int* A_row_ptr, float* x, int n, int nnz) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n) return;

    float yi = 0.0f;
    for (int j = A_row_ptr[i]; j < A_row_ptr[i + 1]; ++j) {
        int col = A_col_ind[j];
        yi += A_val[j] * x[col];
    }

    __syncthreads();

    y[i] = yi;
}
