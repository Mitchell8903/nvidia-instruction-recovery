// task: Sparse matrix-vector multiply (ELL, float, y=A*x, using warp-level primitives for padding)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: float pointer to the non-zero values of the sparse matrix
//         A_col_idx: int pointer to the column indices of the non-zero values
//         x: float pointer to the input vector
//         y: float pointer to the output vector (result)
// bounds: A_val, A_col_idx, and x must have at least n elements. y must have at least m elements.
// launch: gridDim.x = number of rows in A; blockDim.x = warp size (32); blockDim.y = number of columns in blocks
extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col_idx, const float* x, float* y) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    if (row >= gridDim.x || col >= blockDim.y) return;

    __shared__ float s_x[32];
    s_x[threadIdx.x] = (col < blockDim.y) ? x[col] : 0.0f;
    // Removed __syncthreads() here

    const int nvals = A_col_idx[row + 1] - A_col_idx[row];
    float sum = 0.0f;

    for (int i = 0; i < nvals; ++i) {
        if (A_col_idx[row + i] >= col && A_col_idx[row + i] < col + blockDim.y) {
            sum += A_val[row + i] * s_x[A_col_idx[row + i] - row];
        }
    }

    __syncthreads();
    y[row * blockDim.y + col] = sum;
}
