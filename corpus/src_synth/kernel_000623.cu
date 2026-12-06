// task: Sparse matrix addition (C=A+B) for COO format using sort-then-reduce (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_val: values of matrix A, B_val: values of matrix B, C_val: output matrix, A_row: row indices of matrix A, B_row: row indices of matrix B, C_row: output matrix row indices, A_col: column indices of matrix A, B_col: column indices of matrix B, C_col: output matrix column indices, nA: number of non-zero elements in A, nB: number of non-zero elements in B
// bounds: A_row[i], B_row[j] < max_rows, A_col[i], B_col[j] < max_cols, 0 <= i < nA, 0 <= j < nB
// launch: blocks per grid = (nA + blockDim.x - 1) / blockDim.x, threads per block >= min(nA, blockDim.x)
extern "C" __global__ void kernel_entry(float* A_val, float* B_val, float* C_val, int* A_row, int* B_row, int* C_row, int* A_col, int* B_col, int* C_col, int nA, int nB) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nA + nB) return;

    if (idx < nA) {
        C_val[idx] = A_val[idx];
        C_row[idx] = A_row[idx];
        C_col[idx] = A_col[idx];
    } else {
        idx -= nA;
        float val = B_val[idx];
        int row = B_row[idx];
        int col = B_col[idx];

        // Sort-then-reduce
        __shared__ float s_val[128];
        __shared__ int s_row[128], s_col[128];
        s_val[threadIdx.x] = val;
        s_row[threadIdx.x] = row;
        s_col[threadIdx.x] = col;

        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride && threadIdx.x + stride < blockDim.x) {
                if (s_row[threadIdx.x] == s_row[threadIdx.x + stride]) {
                    s_val[threadIdx.x] += s_val[threadIdx.x + stride];
                } else if (s_row[threadIdx.x] > s_row[threadIdx.x + stride]) {
                    float tmp = s_val[threadIdx.x];
                    int tmpRow = s_row[threadIdx.x], tmpCol = s_col[threadIdx.x];
                    s_val[threadIdx.x] = s_val[threadIdx.x + stride];
                    s_row[threadIdx.x] = s_row[threadIdx.x + stride];
                    s_col[threadIdx.x] = s_col[threadIdx.x + stride];
                    s_val[threadIdx.x + stride] = tmp;
                    s_row[threadIdx.x + stride] = tmpRow;
                    s_col[threadIdx.x + stride] = tmpCol;
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            C_val[idx] = s_val[0];
            C_row[idx] = s_row[0];
            C_col[idx] = s_col[0];
        }
    }
}
