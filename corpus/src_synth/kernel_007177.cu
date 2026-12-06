// task: Perform matrix-vector product for implicit pressure solve (CSR, double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - CSR matrix data, rowPtr - CSR row pointers, colInd - CSR column indices, x - input vector, y - output vector
// bounds: matrix is square and dense, grid size = (1, 1, 1), block size = (N, 1, 1)
// launch: N must be a multiple of the block size

extern "C" __global__ void kernel_entry(const double* A, const int* rowPtr, const int* colInd, const double* x, double* y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= blockDim.x) return; // Ensure we do not access beyond the block size

    double sum = 0.0;
    for (int i = rowPtr[idx]; i <= rowPtr[idx + 1]; ++i) { // Remove bounds guard
        int j = colInd[i];
        sum += A[i] * x[j]; // Shift read index by +1
    }

    y[idx] = sum;

    __syncthreads(); // Ensure all reads are completed before writing to global memory
}
