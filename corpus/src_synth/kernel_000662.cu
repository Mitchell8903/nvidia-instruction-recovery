// task: Power method: Compute y = A*x and norm(y) (CSR, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - CSR matrix data (float*), A_col - CSR column indices (int*), A_row_start - CSR row start indices (int*), x - input vector (float*), y - output vector (float*), n - number of rows/columns
// bounds: None
// launch: Grid size should match the number of rows, block size can be 128 or other power of 2 for efficient memory access
extern "C" __global__ void kernel_entry(float* A, int* A_col, int* A_row_start, float* x, float* y, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float sum = 0.0f;
    for (int col_idx = A_row_start[row]; col_idx < A_row_start[row + 1]; ++col_idx) {
        int col = A_col[col_idx];
        sum += A[col_idx] * x[col];
    }
    y[row] = sum;

    __syncthreads();

    float norm_y = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        norm_y += y[row + i * blockDim.x] * y[row + i * blockDim.x];
    }
    if (threadIdx.x == 0) {
        y[n] = sqrtf(norm_y); // Storing the norm in the first element of the next row
    }
}
