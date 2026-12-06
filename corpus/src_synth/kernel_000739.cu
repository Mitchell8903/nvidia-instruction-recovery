// task: Sparse matrix construction from coordinate list, sum duplicates (COO to COO sorted/summed) (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   int n - number of non-zero elements, int* row - row indices, int* col - column indices, float* val - values, int* out_row - output row indices, int* out_col - output column indices, float* out_val - output values
// bounds: n > 0, row[i] >= 0 and row[i] < rows, col[i] >= 0 and col[i] < cols, val[i] is a valid float
// launch: grid-stride loop over all non-zero elements

__device__ void compare_and_merge(int idx1, int idx2, int* out_row, int* out_col, float* out_val) {
    if (out_val[idx1] != 0 && out_val[idx2] == 0) {
        __syncthreads();
        out_row[idx2] = out_row[idx1];
        out_col[idx2] = out_col[idx1];
        out_val[idx2] = out_val[idx1];
    }
}

extern "C" __global__ void kernel_entry(int n, int* row, int* col, float* val, int* out_row, int* out_col, float* out_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out_row[idx] = row[idx];
        out_col[idx] = col[idx];
        out_val[idx] = val[idx];
    }
    __syncthreads();

    for (long long stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (idx + stride < n) {
            compare_and_merge(idx, idx + stride, out_row, out_col, out_val);
        }
        __syncthreads();
    }

    if (idx == 0) {
        int write_idx = atomicAdd((int*)out_row + n - 1, 1);
        out_row[write_idx] = out_row[idx];
        out_col[write_idx] = out_col[idx];
        out_val[write_idx] = out_val[idx];
    }
}
