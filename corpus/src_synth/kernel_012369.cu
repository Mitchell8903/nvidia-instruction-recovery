// task: Sparse matrix-vector multiply (CSR, float, y=A*x)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val: float* - sparse matrix values
//         A_col_ind: int* - column indices of non-zero elements in each row
//         A_row_ptr: int* - pointers to the start of each row in A_col_ind and A_val
//         x: const float* - input vector
//         y: float* - output vector
// bounds: A_val, A_col_ind, A_row_ptr must be valid for their intended sizes
// launch: gridDim.x * blockDim.x should equal the number of rows in the matrix
extern "C" __global__ void kernel_entry(float* A_val, int* A_col_ind, int* A_row_ptr, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < A_row_ptr[gridDim.x]) {
        float sum = 0.0f;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_ind[j];
            sum += A_val[j] * x[col];
        }
        y[row] = sum; // Injected: removed atomicAdd to introduce WAW race
    }
}
