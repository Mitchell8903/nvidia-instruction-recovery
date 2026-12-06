// task: Sparse matrix-vector product for FEM (ELL format, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* A_val, const int* A_col_ind, const int* A_row_ptr, const double* x, double* y, int N, int nnz) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        long long sum = 0.0;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_ind[j];
            double val = A_val[j];
            sum += val * x[col];
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        y[row] = sum;
    }
}
