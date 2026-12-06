// task: Incomplete LU factorization: Apply forward solve L_inv * y (sparse triangular solve, CSR) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* y, const float* A_val, const int* A_row_ptr, const int* A_col_ind) {
    const int n = gridDim.x * blockDim.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    // Apply forward solve L_inv * y
    float sum = y[i];
    for (int j = A_row_ptr[i]; j < A_row_ptr[i+1]; ++j) {
        if (A_col_ind[j] < i) continue;
        sum -= A_val[j] * y[A_col_ind[j]];
    }
    y[i + 1] = sum; // Out-of-bounds write
}
