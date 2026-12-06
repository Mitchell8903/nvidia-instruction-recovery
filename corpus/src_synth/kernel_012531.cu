// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with predicate mask for row processing)
// injection_type: war_data_race

// args:   A_val: pointer to values in CSR matrix, A_col: column indices, A_row: row pointers, x: input vector, y: output vector, mask: predicate mask for rows, n_rows: number of rows in the matrix
// bounds: A_val, A_col, A_row point to valid arrays; x and y have at least n_rows elements; mask has at least n_rows elements; 0 <= A_row[i] < i+1 <= A_row[i+1] <= A_col.length
// launch: gridDim.x * blockDim.x >= n_rows

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row, const float* x, float* y, const char* mask, int n_rows) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;

    if (mask[row]) {
        float sum = 0.0f;
        for (int i = A_row[row]; i < A_row[row + 1]; ++i) {
            int col = A_col[i];
            sum += A_val[i] * x[col];
        }
        y[row] = sum;
    } else {
        y[row] = 0.0f; // Ensure output is zero if row is not processed
    }

    // Removed __syncthreads()
}
