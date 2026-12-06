// task: Sparse tensor-vector multiply (N-dim COO, float, y=T*x, with mode-n contraction and predicate)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input vector (float*), n - size of x, y - output vector (float*), nnz - number of non-zero elements in the sparse tensor, row_indices - row indices of non-zero elements (int*), col_indices - column indices of non-zero elements (int*), values - values of non-zero elements (float*)
// bounds: n > 0, nnz > 0, row_indices and col_indices are valid for [0, n), values is valid for [0, nnz)
// launch: block size should be at least nnz
extern "C" __global__ void kernel_entry(float* x, int n, float* y, int nnz, const int* row_indices, const int* col_indices, const float* values) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= nnz) return;

    y[row_indices[global_id]] += values[global_id] * x[col_indices[global_id]];
}
