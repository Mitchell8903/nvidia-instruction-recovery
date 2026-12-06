// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with pre-computed column loads)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val - values of non-zero elements of sparse matrix A (float*)
//         A_col - column indices corresponding to non-zero elements in A (int*)
//         A_row - row pointers indicating start of each row in A (int*)
//         x     - input vector x (float*)
//         y     - output vector y (float*), result of y = A * x
// bounds: len(A_col) == len(A_val), A_row is valid CSR format, 0 <= i < n_rows for each non-zero element
// launch: 1 block per row with blockDim.x = number of columns in A

__device__ float dotProduct(const float* x, const int* colInd, const float* val, int start, int end) {
    float sum = 0.0f;
    for (int j = start; j < end; ++j) {
        sum += x[colInd[j]] * val[j];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row,
                                       const float* x, float* y) {
    int row = blockIdx.x;
    if (row < A_row[row + 1]) { // Bounds check
        atomicAdd(&y[row], dotProduct(x, A_col, A_val, A_row[row], A_row[row + 1]));
    }
}
