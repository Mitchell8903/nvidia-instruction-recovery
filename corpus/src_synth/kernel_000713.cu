// task: BSR SpMV for float, shared memory tile for matrix values within a block
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input matrix in CSR format, x: input vector, y: output vector, nnz: number of non-zero elements, rowPtr: row pointers array for CSR, colInd: column indices array for CSR
// bounds: rowPtr length = nrows + 1, colInd length = nnz, A[nnz] and x[nrows]
// launch: block size (x) must be power of 2, grid size (y) must be at least 1

__device__ float read_and_reduce(const float* data, int idx) {
    return data[idx];
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* rowPtr, const int* colInd, const float* x, float* y, int nrows, int nnz) {
    __shared__ float tile[128];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int tid = threadIdx.x;

    if (row >= nrows) return;

    tile[tid] = 0.0f;
    for (int k = rowPtr[row]; k < rowPtr[row + 1]; ++k) {
        if (colInd[k] == row) continue; // Skip diagonal
        tile[tid] += A_val[k] * x[colInd[k]];
    }
    __syncthreads();

    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) tile[tid] += tile[tid + s];
        __syncthreads();
    }

    if (tid == 0) y[row] = tile[0];
}
