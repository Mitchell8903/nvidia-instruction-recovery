// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with block-level load balancing)
// injection_type: divergent_thread

// args:   A: csr matrix (rowPtr, colIdx, values), x: input vector, y: output vector, n: number of rows in A, nnz: number of non-zero elements in A
// bounds: rowPtr is length n+1, colIdx and values are length nnz, x and y are length n
// launch: (n / blockDim.x + 1) * blockSize

extern "C" __global__ void kernel_entry(const int* rowPtr, const int* colIdx, const float* values, const float* x, float* y, int n, int nnz) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float sum = 0.0f;
    for (int j = rowPtr[row]; j < rowPtr[row + 1]; ++j) {
        int col = colIdx[j];
        if (col % 2 == 0) { __syncthreads(); } // Divergent barrier
        sum += values[j] * x[col];
    }
    y[row] = sum;
}
