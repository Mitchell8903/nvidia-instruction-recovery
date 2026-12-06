// task: Element-wise add two sparse matrices (COO + COO, float, C=A+B, atomic writes)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: values of matrix A, A_row: row indices of matrix A, A_col: column indices of matrix A, B_val: values of matrix B, B_row: row indices of matrix B, B_col: column indices of matrix B, C_val: output values for matrix C
// bounds: A and B are valid COO format matrices with the same shape. C_val has enough space to store the result.
// launch: Grid stride loop over the number of non-zero elements in A and B.
extern "C" __global__ void kernel_entry(float* A_val, int* A_row, int* A_col, float* B_val, int* B_row, int* B_col, float* C_val) {
    const long long nnz_A = *reinterpret_cast<const long long*>(A_row); // number of non-zero elements in A
    const long long nnz_B = *reinterpret_cast<const long long*>(B_row); // number of non-zero elements in B

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < nnz_A + nnz_B; i += blockDim.x * gridDim.x) {
        if (i <= nnz_A) { // Changed to allow one out-of-bounds write
            int A_index = A_row[i];
            C_val[A_index] = atomicAdd(&C_val[A_index], A_val[i]);
        } else {
            int B_index = B_row[i - nnz_A];
            C_val[B_index] = atomicAdd(&C_val[B_index], B_val[i - nnz_A]);
        }
    }
}
