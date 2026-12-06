// task: Sparse matrix-vector multiply (CSR, double, y=A*x, using `__dmul_rn` for rounding)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix, A_col: column indices, A_rowPtr: row pointers, x: input vector, y: output vector
// bounds: A_rowPtr length is n+1, A_col and A_val lengths are nnz (non-zero elements), x and y lengths are n
// launch: grid stride loop, block size of 256 threads per block

__device__ double dmul_rn(double a, double b) {
    return __dmul_rn(a, b);
}

extern "C" __global__ void kernel_entry(const double* A_val, const int* A_col, const long long* A_rowPtr, const double* x, double* y, int n, int nnz) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    __shared__ double sum_shared[256];
    int tid = threadIdx.x;
    sum_shared[tid] = 0.0;

    for (int k = A_rowPtr[row]; k < A_rowPtr[row + 1]; ++k) {
        int col = A_col[k];
        sum_shared[tid] += dmul_rn(A_val[k], x[col]);
    }

    __syncthreads();

    if (tid == 0) {
        double sum = 0.0;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += sum_shared[i];
        }
        y[row] = sum;
    }
}
