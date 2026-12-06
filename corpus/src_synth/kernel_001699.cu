// task: Sparse matrix vector multiplication (SPMV) for half in CSR format (y=A*x)
// injection_type: safe

// args:   y - output vector, A_vals - non-zero values, A_indices - column indices, A_row_ptr - row pointers, x - input vector, n - number of rows, nnz - number of non-zero elements
// bounds: 0 <= i < n, 0 <= j < nnz, 0 <= row < n, 0 <= col < n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* y, const float* A_vals, const int* A_indices, const int* A_row_ptr, const float* x, int n, int nnz) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= n) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        int col = A_indices[j];
        sum += A_vals[j] * x[col];
    }
    
    y[row] = sum;
}
