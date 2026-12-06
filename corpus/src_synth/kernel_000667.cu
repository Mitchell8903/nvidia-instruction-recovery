// task: Convert CSR to COO format (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input CSR matrix (float), nnz: number of non-zero elements, rowPtr: row pointers array (int), colIdx: column indices array (int)
// bounds: A is a valid CSR matrix with dimensions n x m, nnz <= min(n*m, INT_MAX), rowPtr[0] == 0, rowPtr[n+1] - rowPtr[i] <= m for all i in [0, n]
// launch: gridDim.x * blockDim.x >= nnz

extern "C" __global__ void kernel_entry(float* A, int nnz, int* rowPtr, int* colIdx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nnz) {
        float value = A[idx];
        int row = 0;
        while (row <= nnz && rowPtr[row] <= idx) {
            if (rowPtr[row] == idx) {
                break;
            }
            ++row;
        }
        colIdx[idx] = row;
        A[idx] = value;

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }
}
