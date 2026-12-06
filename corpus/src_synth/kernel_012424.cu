// task: Sparse matrix-vector multiply (CSR, float, y=A*x, batched SpMV for multiple matrices)
// injection_type: oob_write

// args:   A_val pointer to the values of the sparse matrix in CSR format
//         A_row pointer to the row offsets of the sparse matrix in CSR format
//         A_col pointer to the column indices of the sparse matrix in CSR format
//         x vector of input vectors
//         y vector of output vectors (already allocated with batch size)
// bounds: A_val, A_row, A_col must be valid pointers for the given dimensions
// launch: gridDim.x equals batch_size, blockDim.x * blockDim.y equals max(A_col[A_row[i+1]] - A_col[A_row[i]]) for all i

extern "C" __global__ void kernel_entry(const float* const A_val, 
                                        const int* const A_row, 
                                        const int* const A_col, 
                                        const float* const x, 
                                        float* const y) {
    int batch_idx = blockIdx.x;
    int row_start = A_row[batch_idx];
    int row_end = A_row[batch_idx + 1];
    int idx = threadIdx.y * blockDim.x + threadIdx.x;

    if (idx < row_end - row_start) {
        float sum = 0.0f;
        for (int j = row_start; j <= row_end; ++j) { // Changed '<' to '<='
            sum += A_val[j] * x[batch_idx * blockDim.x * blockDim.y + A_col[j]];
        }
        y[batch_idx * blockDim.x * blockDim.y + idx + 1] = sum; // Added '+1'
    }

    __syncthreads();
}
