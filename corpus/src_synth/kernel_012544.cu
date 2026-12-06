// task: Sparse matrix-vector multiply (CSR, float, y=A*x, for symmetric matrices)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val: non-zero elements of the sparse matrix in CSR format, x: input vector, y: output vector
// bounds: none
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of rows in the matrix

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row_ptr, const int* A_col_ind, const float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_row_ptr[gridDim.x]) return;

    __shared__ float shared_y[128];
    shared_y[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
        int col = A_col_ind[k];
        if (col >= row) continue; // Only process the upper triangle since the matrix is symmetric
        shared_y[threadIdx.x] += A_val[k] * x[col];
    }

    __syncthreads();
    y[row] = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        // Injected WAW data race: remove atomicAdd and replace with plain write
        y[row] = shared_y[i]; // Non-atomic write instead of atomicAdd
    }
}
