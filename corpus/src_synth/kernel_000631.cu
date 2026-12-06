// task: Sparse matrix scaling (A=alpha*A) for COO values (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   alpha - double, A - double*, row - int*, col - int*, nnz - int
// bounds: alpha is a scalar, A, row, col are valid pointers, nnz > 0, row[i] and col[i] within [0, n-1]
// launch: gridDim.x * blockDim.x >= nnz

extern "C" __global__ void kernel_entry(double alpha, double* A, int* row, int* col, int nnz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nnz) {  // Injected out-of-bounds write
        A[idx] *= alpha;  // Writing to A[nnz], which is out of bounds
    }
}
