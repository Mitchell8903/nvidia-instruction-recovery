// task: Sparse matrix-vector product for FEM (COO format, double)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int n, int nnz, double* x, double* val, int* row_ptr, int* col_ind, double* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n) return;

    double sum = 0.0;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        int j = col_ind[k];
        sum += val[k] * x[j];
    }
    y[i + 1] = sum; // Out-of-bounds write
}
