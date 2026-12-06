// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with pinned memory for host-side x and y)
// injection_type: oob_read

// args:   A_rows - number of rows in A (int)
//         A_cols - number of columns in A (int)
//         A_nnz  - number of non-zero elements in A (int)
//         A_col_ind - column indices for non-zero elements (int* on host, pinned)
//         A_val   - values for non-zero elements (float* on host, pinned)
//         x       - input vector (float* on host, pinned)
//         y       - output vector (float* on device, not initialized)
// bounds: A_rows > 0, A_cols > 0, A_nnz >= 0, A_col_ind[0:A_nnz] < A_cols
// launch: gridDim.x * blockDim.x >= A_rows

extern "C" __global__ void kernel_entry(int A_rows, int A_cols, int A_nnz, const int* A_col_ind, const float* A_val, const float* x, float* y) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= static_cast<long long>(A_rows)) return;

    __shared__ float s_y[256];
    s_y[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int nnz_index = row * A_cols; nnz_index < (row + 1) * A_cols; ++nnz_index) {
        int col = A_col_ind[nnz_index];
        if (col >= A_cols) continue;
        s_y[threadIdx.x] += A_val[nnz_index] * x[col + 1]; // OOB read here
    }
    __syncthreads();

    atomicAdd(y + row, s_y[threadIdx.x]);
}
