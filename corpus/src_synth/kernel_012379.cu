// task: Sparse matrix-vector multiply (CSR, float, y=A*x, fused ReLU activation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   y - output vector (float*), A - CSR matrix (int*, float*, int*), x - input vector (float*), row_ptr - CSR row pointers (int*), col_ind - CSR column indices (int*), num_rows - number of rows in matrix (int)
// bounds: 0 <= i < num_rows for valid output, A is a valid CSR matrix with size num_rows x max_col
// launch: gridDim.x * blockDim.x should be at least num_rows

extern "C" __global__ void kernel_entry(float* y, const int* row_ptr, const float* val, const int* col_ind, const float* x, int num_rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_rows) return;

    float sum = 0.0f;
    for (int j = row_ptr[i]; j < row_ptr[i + 1]; ++j) {
        sum += val[j] * x[col_ind[j]];
    }

    y[i] = max(0.0f, sum); // ReLU activation
}
