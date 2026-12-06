// task: Compute row-wise product of sparse matrix (CSR, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val - values of non-zero elements of the CSR matrix (float)
//         A_col - column indices of non-zero elements of the CSR matrix (int)
//         A_rowPtr - row pointers of the CSR matrix (int)
//         x - input vector (float)
//         y - output vector (float)
// bounds: 0 <= i < num_rows, 0 <= j < num_cols
// launch: gridDim.x * blockDim.x >= num_rows

__device__ float dotProduct(const float* A_val, const int* A_col, const int row_start, const int row_end, const float* x) {
    float sum = 0.0f;
    for (int j = row_start; j <= row_end; ++j) { // Change '<' to '<='
        sum += A_val[j] * x[A_col[j]]; // Change 'A_col[j]' to 'A_col[j + 1]'
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_rowPtr, const float* x, float* y, const int num_rows) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        y[row] = dotProduct(A_val, A_col, A_rowPtr[row], A_rowPtr[row + 1], x);
    }
}
