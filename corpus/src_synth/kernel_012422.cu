// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using atomicMin for output)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val: pointer to sparse matrix values, A_col: pointer to column indices, A_row_start: pointer to row start indices, x: input vector, y: output vector, n: number of rows in the matrix
// bounds: A is a valid CSR matrix with dimensions n x m, x has length m, y has length n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row_start, float* x, float* y, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < n) {
        float sum = 0.0f;
        for (int i = A_row_start[row]; i < A_row_start[row + 1]; ++i) {
            int col = A_col[i];
            sum += A_val[i] * x[col];
        }
        // Remove __syncthreads() here
        y[row] = sum; // WAR race: thread may write to y[row] before all reads from x[] are complete
    }
}
