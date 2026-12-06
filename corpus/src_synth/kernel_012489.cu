// task: Sparse outer product of two dense vectors (DENSE to COO, float, A=x*y^T)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input vector x, B: input vector y, C: output matrix in COO format, n: size of vectors/matrices
// bounds: A and B must be at least n elements long; C must have enough space to store the non-zero elements
// launch: gridDim.x * blockDim.x >= n

__device__ __forceinline__ float multiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int* rowIndices, int* colIndices, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float result = multiply(A[idx], B[idx]);
        C[0] += result;
        rowIndices[0] = idx;
        colIndices[0] = idx;
    }
}
