// task: FEM 3D sparse matrix-vector product with shared memory caching for rows (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: float* - sparse matrix in CSR format, x: float* - input vector, y: float* - output vector, row_ptr: int* - row pointer array of the sparse matrix, col_ind: int* - column index array of the sparse matrix
// bounds: A and x have the same number of rows. y has the same number of rows as A. row_ptr and col_ind are valid CSR indices for A.
// launch: grid stride loop over rows, shared memory caching for non-zero elements in each row

__device__ __forceinline__ float dot_product(int n, const float* x, const int* idx, const float* val) {
    float result = 0.0f;
    for (int i = 0; i < n; ++i) {
        result += x[idx[i]] * val[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(int rows, int cols, const float* A, const float* x, float* y, const int* row_ptr, const int* col_ind) {
    __shared__ float s_A[128];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    int start = row_ptr[row];
    int end = row_ptr[row + 1];
    int num_nz = end - start;

    // Load non-zero elements into shared memory
    for (int i = 0; i < num_nz; ++i) {
        s_A[i] = A[start + i];
    }
    __syncthreads();

    // Compute dot product of row with x
    float result = dot_product(num_nz, x, col_ind + start, s_A);

    // Store the result in y (WAW data race)
    y[row] = result;  // Removed atomicAdd and threadIdx.x guard
}
