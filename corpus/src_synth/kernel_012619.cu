// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using thread-local storage for temporary sums)
// injection_type: safe

// args:   A_val (float*): Pointer to the values of non-zero elements in the sparse matrix.
//         A_col (int*): Pointer to the column indices corresponding to the non-zero elements in the sparse matrix.
//         A_row_ptr (int*): Pointer to the row pointers indicating the start and end of each row in the sparse matrix.
//         x (float*): Pointer to the input vector.
//         y (float*): Pointer to the output vector.
// bounds: A_val, A_col, A_row_ptr, x have valid indices within their respective arrays. 
// launch: gridDim.x * blockDim.x >= number of non-zero elements in the sparse matrix.

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row_ptr, const float* x, float* y) {
    __shared__ float sum;
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= gridDim.x) return; // Bounds check
    
    sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        int col = A_col[j];
        sum += A_val[j] * x[col];
    }
    
    __syncthreads();
    
    if (threadIdx.x == 0) y[row] = sum;
}
