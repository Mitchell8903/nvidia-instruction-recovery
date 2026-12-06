// task: CEM sparse matrix-vector product (COO, double)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* const row, const int* const col, const double* const val, const double* const vec, double* const res, const int nnz, const int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // OOB WRITE: change < to <=
        res[idx] = 0.0;  // OOB WRITE: change out[tid] to out[tid+1]
        for (int j = 0; j < nnz; ++j) {
            if (col[j] == idx) {
                res[idx] += row[j] * vec[col[j]];
            }
        }
    }
}
