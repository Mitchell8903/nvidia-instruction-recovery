// task: Solve sparse linear system for pose graph using Conjugate Gradient (float, preconditioned).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - sparse matrix in CSR format (float), x - solution vector (float), b - right-hand side (float)
// bounds: A is non-empty, square, and symmetric; x and b have the same size as A's rows; x and b are initialized
// launch: gridDim.x = ceil(n / blockDim.x), blockDim.x must divide n

extern "C" __global__ void kernel_entry(float* A_val, int* A_col_ind, int* A_row_ptr, float* x, float* b, int n) {
    __shared__ float s_x, s_y;

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float r = 0.0f, Ap = 0.0f;
    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        int col = A_col_ind[i];
        float val = A_val[i];
        s_x = x[col];
        // Removed __syncthreads()
        r += b[row] * s_x;
        Ap += s_x * (s_y * val);
        __syncthreads();
    }
    __syncthreads();

    if (row == 0) {
        float alpha = r / Ap;
        for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
            int col = A_col_ind[i];
            x[col] -= alpha * s_y;
        }
    }
    __syncthreads();

    float new_r = 0.0f;
    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        int col = A_col_ind[i];
        float val = A_val[i];
        s_x = x[col];
        __syncthreads();
        new_r += b[row] * s_x;
    }
    __syncthreads();

    if (row == 0) {
        float beta = new_r / r;
        for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
            int col = A_col_ind[i];
            x[col] += beta * s_y;
        }
    }
}
