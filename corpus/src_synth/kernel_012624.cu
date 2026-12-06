// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__ldg` for x vector access)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: values of the sparse matrix in CSR format
//         A_col_ind: column indices corresponding to A_val
//         A_row_ptr: row pointers for row starts
//         x: input vector (float*)
//         y: output vector (float*)
// bounds: A_val, A_col_ind, A_row_ptr have the same length equal to nnz
//         x has at least n elements
//         y has at least m elements
// launch: gridDim.x * blockDim.x >= m
extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col_ind, const int* A_row_ptr, const float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    const int m = A_row_ptr[row+1];
    const int start = __ldg(&A_row_ptr[row]);
    float sum = 0.0f;

    for (int j = start; j < m; ++j) {
        int col = __ldg(&A_col_ind[j]);
        float val = __ldg(&A_val[j]);
        sum += val * x[col];
    }

    y[row] = sum;
}
