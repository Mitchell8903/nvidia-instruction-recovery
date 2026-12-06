// task: SpMV with explicitly prefetching x vector values (CSR, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: non-zero values of the matrix in CSR format
//         A_col: column indices corresponding to A_val
//         A_rowPtr: row pointers for the matrix in CSR format
//         x: input vector
//         y: output vector
// bounds: A_val, A_col, and A_rowPtr must have a size of at least A_rowPtr[numRows]
// launch: (numCols + blockDim.x - 1) / blockDim.x threads per block, grid stride loop

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_rowPtr, const float* x, float* y) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int numCols = A_rowPtr[row + 1] - A_rowPtr[row];

    if (row >= gridDim.y * blockDim.y || row >= numCols) {
        return;
    }

    extern __shared__ float x_shared[];
    int shared_idx = threadIdx.x;
    if (shared_idx < numCols) {
        x_shared[shared_idx] = x[A_col[A_rowPtr[row] + shared_idx]];
    }
    __syncthreads();

    float y_val = 0.0f;
    for (int j = A_rowPtr[row]; j <= A_rowPtr[row + 1]; ++j) { // changed '<' to '<='
        y_val += A_val[j] * x_shared[threadIdx.x];
    }

    y[row] = y_val; // oob write here
}
