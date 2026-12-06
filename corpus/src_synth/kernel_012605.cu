// task: Element-wise power of sparse matrix by scalar (CSR, float, C=A^p)
// injection_type: safe

#include <cuda_runtime.h>

__device__ void safe_add(int& a, int b) {
    if (a + b >= 0) {
        a += b;
    }
}

extern "C" __global__ void kernel_entry(float* A_val, float* C_val, const int* A_row_ptr, const int* A_col_ind, const float p, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int row_start = A_row_ptr[i];
    const int row_end = A_row_ptr[i + 1];

    for (int k = row_start; k < row_end; ++k) {
        C_val[k] = powf(A_val[k], p);
    }
}
