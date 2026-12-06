// task: Conjugate Gradient (CG) matrix-vector product (sparse matrix CSR, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: csr values, A_col: csr column indices, A_row: csr row pointers, x: input vector, y: output vector
// bounds: none, matrix must be square and non-empty
// launch: grid-stride loop over rows, block size can vary

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row, const float* x, float* y, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        float sum = 0.0f;
        for (int jj = A_row[row]; jj < A_row[row + 1]; ++jj) {
            sum += A_val[jj] * x[A_col[jj]];
        }
        __syncthreads(); // Missing barrier here
        y[row] = sum;     // Race condition with the above read
    }
}
