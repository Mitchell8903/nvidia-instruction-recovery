// task: FEM 2D sparse matrix-vector product with row-wise shared memory caching (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix, B: input vector, C: output vector, row_ptr: row pointers of the sparse matrix, col_idx: column indices of the sparse matrix, nnz: number of non-zero elements
// bounds: A is a square matrix with dimensions NxN, B and C are vectors with length N, row_ptr has length N+1, col_idx has length nnz
// launch: gridDim.x * blockDim.x >= N

__device__ float dot_product(float* x, float* y, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int* row_ptr, int* col_idx, int nnz, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) {
        return;
    }

    extern __shared__ float sA[];
    float sum = 0.0f;

    // Load matrix row into shared memory
    int start = row_ptr[row];
    int end = row_ptr[row + 1];
    for (int i = start; i < end; ++i) {
        if (threadIdx.x == col_idx[i]) {
            sum += sA[threadIdx.x] * B[row];
        }
        sA[threadIdx.x] = A[col_idx[i]];
        __syncthreads();
    }

    C[row] = sum;
}
