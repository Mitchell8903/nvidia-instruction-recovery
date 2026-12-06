// task: Sparse matrix-vector multiply (CSR, float, y=A*x, for graph traversal with path length limit)
// injection_type: war_data_race

// args:   ArowPtr: row pointer of CSR matrix, AcolInd: column index of CSR matrix, Aval: non-zero values of CSR matrix, x: input vector, y: output vector, n: number of rows in the matrix, nnz: number of non-zero elements in the matrix, limit: path length limit
// bounds: ArowPtr is at least n+1 long, AcolInd and Aval are at least nnz long, x and y are at least n long, limit is a positive integer
// launch: grid-stride loop over rows, block size should be at least 32 for efficient shared memory usage

extern "C" __global__ void kernel_entry(const int* ArowPtr, const int* AcolInd, const float* Aval, const float* x, float* y, int n, int nnz, int limit) {
    __shared__ float s_x[32];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        s_x[threadIdx.x] = 0.0f;
        for (int k = ArowPtr[row]; k < ArowPtr[row + 1]; ++k) { // Removed __syncthreads()
            int col = AcolInd[k];
            if (col >= row && col <= limit) {
                s_x[threadIdx.x] += Aval[k] * x[col];
            }
        }
        __syncthreads();
        atomicAdd(&y[row], s_x[threadIdx.x]);
    }
}
