// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using bank-conflict-free shared memory for x)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val - CSR values array, A_col - CSR column indices array, A_rowPtr - CSR row pointer array, x - input vector, y - output vector
// bounds: A is m x n matrix, x is n-size vector, y is m-size vector
// launch: 1D block with blockDim.x threads, gridDim.x blocks

__device__ void load_shared(float* sharedX, float* x, int tid, int nx) {
    if (tid < nx) {
        sharedX[tid] = x[tid];
    } else {
        sharedX[tid] = 0.0f;
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_rowPtr, float* x, float* y) {
    int rowId = blockIdx.x * blockDim.x + threadIdx.x;
    int nx = gridDim.x * blockDim.x;
    extern __shared__ float sharedX[];

    load_shared(sharedX, x, threadIdx.x, nx);

    if (rowId < A_rowPtr[gridDim.x]) {
        float sum = 0.0f;
        for (int j = A_rowPtr[rowId]; j <= A_rowPtr[rowId + 1]; ++j) { // Change '<' to '<='
            int colId = A_col[j];
            sum += sharedX[colId] * A_val[j];
        }
        y[rowId] = sum;
    }
}
