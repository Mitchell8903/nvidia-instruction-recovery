// task: Sparse matrix-matrix multiplication (CSR x DENSE, half, C=A*B, output C is dense)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_csr_row_ptr: row pointers of CSR matrix A, A_csr_col_ind: column indices of CSR matrix A, A_csr_val: values of CSR matrix A, B_dense: dense matrix B, C_dense: output dense matrix C
// bounds: A_csr_row_ptr has (M+1) elements, A_csr_col_ind and A_csr_val have the same length, B_dense is MxN, C_dense is MxN
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int* A_csr_row_ptr, int* A_csr_col_ind, float* A_csr_val, float* B_dense, float* C_dense) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= gridDim.y * blockDim.y || col >= gridDim.x * blockDim.x) return;

    __shared__ float shared_A[16][16];

    int start = A_csr_row_ptr[row];
    int end = A_csr_row_ptr[row + 1];
    float sum = 0.0f;

    for (int k = start; k < end; ++k) {
        const int col_a = A_csr_col_ind[k];
        if (col_a < gridDim.x * blockDim.x) {
            shared_A[threadIdx.y][threadIdx.x] = B_dense[col_a * blockDim.y + threadIdx.y];
            __syncthreads();

            sum += A_csr_val[k] * shared_A[threadIdx.y][threadIdx.x];
            __syncthreads();
        }
    }

    C_dense[row * gridDim.x * blockDim.x + col] = sum;
}
