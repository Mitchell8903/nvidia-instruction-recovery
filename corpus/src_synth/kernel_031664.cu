// task: Sparse matrix-vector product (CSR, int8 for binary matrices)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - pointer to CSR row offsets (int), CsrCol - pointer to CSR column indices (int), B - pointer to vector (char), C - pointer to output vector (char)
// bounds: A, CsrCol are valid pointers for the given number of rows and non-zero elements. B is a vector of length equal to the number of columns in the matrix. C is a vector of length equal to the number of rows in the matrix.
// launch: Grid size should be at least (num_rows + block_size - 1) / block_size, with each thread handling one row.

extern "C" __global__ void kernel_entry(int* A, int* CsrCol, char* B, char* C, int num_rows, int num_cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        char sum = 0;
        for (int i = A[row]; i <= A[row + 1]; ++i) { // Out-of-bounds read here
            int col = CsrCol[i];
            sum += B[col];
        }
        C[row] = sum;
    }
}
