// task: Sparse matrix element-wise addition with scalar (C=A+scalar) for CSR (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, const float scalar, int nnz, int rowPtrSize, const int* rowPtr, const int* colIdx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nnz) {
        int i = rowPtr[idx / blockDim.x] + (idx % blockDim.x);
        C[i] = A[i] + scalar;  // Missing __syncthreads()
    }
}
