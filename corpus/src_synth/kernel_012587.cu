// task: Sparse matrix-vector multiply (CSR, float, y=A*x, for sparse Boolean matrices)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_val,  // Sparse matrix values (float)
    const int*   A_col,  // Sparse matrix column indices
    const int*   A_rowPtr,// Sparse matrix row pointers
    const float* x,      // Input vector (float)
    float*       y,      // Output vector (float)
    int          N,        // Number of rows/columns in the matrix
    int          nnz)      // Number of non-zero elements in the matrix
{
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float sum = 0.0f;
        for (int k = A_rowPtr[i]; k < A_rowPtr[i + 1]; ++k) {
            sum += A_val[k] * x[A_col[k]];
        }
        y[i] = sum;  // Vulnerable: write-after-write race
    }
}
