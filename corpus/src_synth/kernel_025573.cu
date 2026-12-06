// task: Sparse vector-matrix multiplication (SVPM, COO format) (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A[nnz]: non-zero values of matrix A in float; Ci[cn]: column indices for non-zero elements in int; Ri[rn]: row pointers for non-zero elements in int; B[mn]: matrix B in float; C[mn]: output matrix C in float; m: number of rows in matrix A and C; n: number of columns in matrix A and rows in B; k: number of columns in B
// bounds: A and Ci have the same length (nnz); Ri is a valid row pointer array for nnz non-zero elements; B has dimensions mn; C has dimensions mn
// launch: grid size (m, 1), block size (n / blockDim.x, 1)
extern "C" __global__ void kernel_entry(float* A, int* Ci, int* Ri, float* B, float* C, int m, int n, int k) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= m) return;

    float sum = 0.0f;
    for (int i = Ri[row]; i <= Ri[row + 1]; ++i) { // Change < to <=
        int col = Ci[i];
        if (col < n) {
            sum += A[i] * B[col * k + threadIdx.x]; // Change a[i] to a[i + 1]
        }
    }

    __syncthreads();

    C[row * n + threadIdx.x] = sum;
}
