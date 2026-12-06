// task: Line outage distribution factor (LODF) matrix calculation (float sparse matrix)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input sparse matrix in CSR format (float), nnz - number of non-zero elements (int), out - output LODF matrix (float)
// bounds: A is valid for indices [0, rows-1] and columns [0, cols-1], nnz <= rows * cols
// launch: At least one block per row with grid stride loop

extern "C" __global__ void kernel_entry(const float* A, int nnz, float* out) {
    const int row = blockIdx.x;
    const int cols = blockDim.x;

    if (row >= gridDim.x) return;

    // Initialize output for the current row
    out[row * cols + threadIdx.x] = 0.0f;

    __syncthreads();

    // Iterate over non-zero elements in the current row
    for (int i = row * nnz; i < (row + 1) * nnz; ++i) {
        const int col = A[i]; // Assuming column index is stored in A[nnz+i]
        if (col >= cols) continue;

        // Perform LODF calculation and accumulate
        out[row * cols + col] += A[i + nnz * 2]; // Assuming value is stored in A[nnz*2+i]

        __syncthreads();
    }
}
