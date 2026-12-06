// task: Sparse matrix-vector multiply (CSR, float, y=A*x, multiple RHS vectors (SpMM-like))
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val - values array of the CSR matrix (float)
//         A_col - column indices array of the CSR matrix (int)
//         A_rowPtr - row pointers array of the CSR matrix (int)
//         x - input vector (float), size is n
//         y - output vector (float), size is m
// bounds: A_val, A_col, A_rowPtr are properly allocated and initialized for a valid CSR matrix
// launch: gridDim.x * blockDim.x must be greater than or equal to m
extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_rowPtr, float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    int m = A_rowPtr[row + 1] - A_rowPtr[row];
    if (m == 0) return;

    __shared__ float s_x[256];
    s_x[threadIdx.x] = x[row];
    __syncthreads();

    float sum = 0.0f;
    for (int i = A_rowPtr[row]; i <= A_rowPtr[row + 1]; ++i) { // Injection: change "<" to "<="
        int col = A_col[i];
        if (col == row) {
            sum += s_x[threadIdx.x] * A_val[i];
        }
    }

    y[row] = sum;
}
