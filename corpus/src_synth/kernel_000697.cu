// task: SpMM for Graph BLAS (GrB_mxm) style operations (semiring, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A matrix in CSR format with values as floats, B dense matrix of floats, C output matrix of floats
// bounds: A is m x k, B is k x n, C is m x n
// launch: m * n blocks, 1 thread per block
extern "C" __global__ void kernel_entry(
    const float* A_val, const int* A_row_ptr, const int* A_col_idx,
    const float* B, float* C,
    int m, int n, int k) {

    // Indices for global memory access
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) return;

    float acc = 0.0f;
    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        int j = A_col_idx[i];
        if (j == col) {
            acc += A_val[i] * B[j];
        }
    }

    // Race condition here: read from C before write to it
    C[row * n + col] = acc;  // Removed __syncthreads() or replaced __threadfence()
}
