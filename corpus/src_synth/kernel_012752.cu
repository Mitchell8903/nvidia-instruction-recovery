// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `__brevll` for 64-bit bit reversal)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

extern "C" __global__ void kernel_entry(
    const float *A_val, const int *A_col_ind, const int *A_row_ptr,
    const float *x, float *y, int M, int N) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        int col = A_col_ind[j];
        sum += A_val[j] * x[col];
    }
    y[row + 1] = sum; // Out-of-bounds write
}
