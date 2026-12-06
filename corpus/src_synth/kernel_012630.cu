// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `cudaFuncCachePreferL1` cache config)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void sparse_mat_vec(const float* A_val, const int* A_col_ind, const int* A_row_ptr, const float* x, float* y, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    y[row] = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        y[row] += A_val[j] * x[A_col_ind[j]];
    }
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col_ind, const int* A_row_ptr, const float* x, float* y, int n) {
    sparse_mat_vec(A_val, A_col_ind, A_row_ptr, x, y, n);
}

void set_cache_config() {
    cudaFuncSetCacheConfig(kernel_entry, cudaFuncCachePreferL1);
}
