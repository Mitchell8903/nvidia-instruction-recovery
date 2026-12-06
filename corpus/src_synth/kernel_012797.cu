// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is CSR, with `cuda::atomic_ref` and `cuda::thread_scope::block`)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_val, const int* A_rowPtr, const int* A_colIdx,
    const float* B_val, const int* B_rowPtr, const int* B_colIdx,
    float* C_val, int* C_rowPtr, int* C_colIdx,
    int N, int M, int K
) {
    extern __shared__ float s_A[];
    extern __shared__ float s_B[];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= M) return;

    int a_start = A_rowPtr[row];
    int a_end = A_rowPtr[row + 1];

    float C_val_acc = 0.0f;
    for (int k = a_start; k < a_end; ++k) {
        int a_col = A_colIdx[k];
        float a_val = A_val[k]; // OOB READ: should be A_val[k]

        if (a_col >= col && a_col < M) {
            int b_start = B_rowPtr[a_col];
            int b_end = B_rowPtr[a_col + 1];

            for (int j = b_start; j < b_end; ++j) {
                int b_col = B_colIdx[j];
                float b_val = B_val[j];

                if (b_col == col) {
                    C_val_acc += a_val * b_val;
                    break;
                }
            }
        }
    }

    s_A[threadIdx.x] = C_val_acc;
    __syncthreads();

    int write_idx = row * M + col;
    if (write_idx < N * M) {
        C_val[write_idx] = s_A[col];
    }
}
