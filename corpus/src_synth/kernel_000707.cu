// task: CSR SpMV for float, warp-per-row, with warp-shuffling for reductions
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val (float*): pointer to values in the CSR matrix
//         A_row_ptr (int*): pointer to row pointers in the CSR matrix
//         A_col_idx (int*): pointer to column indices in the CSR matrix
//         x (float*): vector of size n
//         y (float*): output vector of size m
// bounds: A_val, A_row_ptr, A_col_idx are valid for 0 <= i < nnz
//         x is valid for 0 <= j < n
// launch: gridDim.x * blockDim.x should be at least m

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, int* A_col_idx, float* x, float* y) {
    const int m = gridDim.x * blockDim.x;
    const int n = blockDim.y;
    const int tid = threadIdx.x;
    const int wid = threadIdx.y;

    __shared__ float s_vals[32];

    float sum = 0.0f;
    for (int row = wid; row < m; row += blockDim.y) {
        int start = A_row_ptr[row];
        int end = A_row_ptr[row + 1];

        for (int k = start; k < end; ++k) {
            int col = A_col_idx[k];
            if (col >= n) continue;
            float val = A_val[k] * x[col];
            s_vals[tid] += val;
        }

        __syncthreads();
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_vals[tid] += s_vals[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            atomicAdd(&y[row], s_vals[0]); // Injection: out-of-bounds write
        }
    }
}
