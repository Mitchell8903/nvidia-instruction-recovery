// task: Sparse matrix-vector multiply (CSR, float, y=A*x, for batched execution using `cudaLaunchCooperativeKernel`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void sparse_mat_vec_mult(float* A_val, int* A_row_ptr, int* A_col_ind, float* x, float* y, int N, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    __shared__ float s_x[256];
    s_x[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        int col = A_col_ind[i];
        if (col >= M) break;
        s_x[threadIdx.x] += A_val[i] * x[col];
    }
    __syncthreads();

    // Injected vulnerability: replace atomicAdd with a plain write
    y[row] = s_x[threadIdx.x];
}

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, int* A_col_ind, float* x, float* y, int N, int M) {
    sparse_mat_vec_mult(A_val, A_row_ptr, A_col_ind, x, y, N, M);
}
