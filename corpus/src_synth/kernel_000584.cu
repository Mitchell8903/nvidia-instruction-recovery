// task: HYB SpMV for float, explicit L2 cache hint for COO part indices
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix (float)
//         A_col: column indices of the sparse matrix (int)
//         A_row_ptr: row pointers of the sparse matrix (int)
//         x: input vector (float)
//         y: output vector (float)
// bounds: A_col is sorted within each row
// launch: 1D block, with blockDim.x = warp size (32) or multiple of warp size

__device__ float l2_cache_hint(float value) {
    return __ldca(&value);
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row_ptr, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_row_ptr[gridDim.x]) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        int col = A_col[j];
        sum += l2_cache_hint(A_val[j]) * x[col];
    }
    y[row] = sum;  // Vulnerability: out-of-bounds write
}
