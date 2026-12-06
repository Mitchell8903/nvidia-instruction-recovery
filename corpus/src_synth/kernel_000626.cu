// task: Sparse matrix element-wise product (C=A.*B) for COO (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - float*, B - float*, C - float*, nnz - int, row_ptr - int*
// bounds: A, B, C are of size at least nnz * sizeof(float), row_ptr is of size at least (nnz+1) * sizeof(int)
// launch: grid stride loop over all non-zero elements
extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int nnz, const int* row_ptr) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < nnz) {
        C[index] = A[index] * B[index]; // Removed __syncthreads()
    }
}
