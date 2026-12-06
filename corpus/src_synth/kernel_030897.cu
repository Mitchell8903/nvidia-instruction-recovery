// task: FEM 2D sparse matrix-vector product with a row-major format (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A[] - sparse matrix in row-major format, values[]
//         x[] - input vector
//         y[] - output vector
// bounds: A is MxN with M rows and N columns, non-zero entries stored as (row, col, value)
// launch: grid stride loop over the number of columns
extern "C" __global__ void kernel_entry(float* A_values, int* A_row_indices, int* A_col_indices, float* x, float* y, int M, int N) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float sum = 0.0f;
    for (int row = A_row_indices[tid]; row < A_row_indices[tid + 1]; ++row) {
        sum += A_values[row] * x[A_col_indices[row]];
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
    y[tid] = sum;
}
