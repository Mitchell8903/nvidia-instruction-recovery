// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__fma_rn` for double precision)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float fma_rn(float a, float b, float c) {
    return (a * b + c);
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row_ptr, const int* A_col_idx, const float* x, float* y, int N, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j <= A_row_ptr[row + 1]; ++j) { // Change '<' to '<='
        int col = A_col_idx[j];
        sum = fma_rn(A_val[j], x[col], sum);
    }
    y[row] = sum;
}
