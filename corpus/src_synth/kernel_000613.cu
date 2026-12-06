// task: Blocked COO SpMM for float (C=A*B), A sparse, B dense, C dense, with cooperative groups for block-level products
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_row_ptr: row pointers of sparse matrix A, B_col: columns of dense matrix B, C: output dense matrix C
// bounds: A is m x k, B is k x n, C is m x n, row_ptr has m+1 elements
// launch: gridDim.x * blockDim.x should be at least m, and gridDim.y * blockDim.y should be at least n

__device__ float safe_load(const float* arr, int idx) {
    return __shfl_sync(0xFFFFFFFF, idx < 0 ? 0.0f : arr[idx], idx < 0 ? 0 : idx);
}

extern "C" __global__ void kernel_entry(const float* A_row_ptr, const float* B_col, float* C) {
    int m = gridDim.x * blockDim.x;
    int n = gridDim.y * blockDim.y;

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col >= n) return;

    float sum = 0.0f;

    int start = A_row_ptr[row];
    int end = A_row_ptr[row + 1];

    for (int k = start; k < end; ++k) {
        int B_idx = row * n + col;
        float A_val = A_row_ptr[k];
        float B_val = safe_load(B_col, B_idx + 1); // Injected oob_read vulnerability
        sum += A_val * B_val;
    }

    C[row * n + col] = sum;
}
