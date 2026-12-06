// task: Convert COO to CSC format (float, with counting sort approach)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_row_ptr: input row pointer, in_col_ind: input column indices, out_val: output values, out_col_ptr: output column pointer, n: number of non-zero elements, m: number of columns
// bounds: n > 0, m > 0
// launch: grid size (m + blockDim.x - 1) / blockDim.x blocks per row, block size at least m
extern "C" __global__ void kernel_entry(char* in_row_ptr, char* in_col_ind, float* out_val, int* out_col_ptr, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m) {
        out_col_ptr[idx] = 0;
    }
    __syncthreads();

    for (int i = 0; i < n; ++i) {
        int row = in_row_ptr[i];
        int col = in_col_ind[i];
        if (col == idx) {
            atomicAdd(&out_val[out_col_ptr[col]], 1.0f);
        }
    }

    __syncthreads();
}
