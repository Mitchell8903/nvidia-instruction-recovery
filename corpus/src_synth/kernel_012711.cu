// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using unified memory for A, x, y)
// injection_type: waw_data_race

// args:   A_val: CSR values, A_row_ptr: CSR row pointers, A_col_ind: CSR column indices, x: input vector, y: output vector
// bounds: A is m x n, x has length n, y has length m
// launch: gridDim.x * blockDim.x >= m

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, int* A_col_ind, float* x, float* y) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < gridDim.x * blockDim.x) {
        for (int k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
            y[row] += A_val[k] * x[A_col_ind[k]]; // Non-atomic write
        }
    }
}
