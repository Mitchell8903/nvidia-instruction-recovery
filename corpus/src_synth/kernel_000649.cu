// task: Conjugate Gradient: Compute residual r = b - A*x where A*x is CSR SpMV (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   b: input vector, x: input vector, r: output vector, A_val: CSR values, A_rowPtr: CSR row pointers, A_colInd: CSR column indices, n: size of vectors
// bounds: A must be an n x n matrix in CSR format with non-empty rows; b and x must have length n; r will have length n
// launch: grid-stride loop over n elements

__device__ float spmv(float* A_val, int* A_rowPtr, int* A_colInd, float* x, long long i) {
    float sum = 0.0f;
    for (int j = A_rowPtr[i]; j < A_rowPtr[i + 1]; ++j) {
        sum += A_val[j] * x[A_colInd[j]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* b, float* x, float* r, float* A_val, int* A_rowPtr, int* A_colInd, long long n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove __syncthreads() to introduce race condition
        r[idx] = b[idx] - spmv(A_val, A_rowPtr, A_colInd, x, idx);
    }
}
