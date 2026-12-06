// task: CSR SpMV with explicit __ldg for matrix values (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* csr_vals, const int* csr_row_ptr, const int* csr_col_ind, const float* vec_x, float* vec_y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (idx < csr_row_ptr[csr_col_ind[idx]]) {
        long long row_start = csr_row_ptr[csr_col_ind[idx]];
        long long row_end = csr_row_ptr[csr_col_ind[idx] + 1];

        for (; row_start < row_end; ++row_start) {
            sum += __ldg(&csr_vals[row_start]) * __ldg(&vec_x[csr_col_ind[row_start]]);
        }
    }

    vec_y[idx] = sum; // WAW race here: multiple threads write to the same address without coordination.
}
