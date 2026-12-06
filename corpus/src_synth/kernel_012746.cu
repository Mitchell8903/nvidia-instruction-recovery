// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `__assert` for runtime checks)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val - pointer to non-zero values of the sparse matrix A
//         A_col - pointer to column indices of the sparse matrix A
//         A_row_ptr - pointer to row pointers of the sparse matrix A
//         x - input vector
//         y - output vector
// bounds: none
// launch: grid-stride loop, each block processes a row of A
extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row_ptr, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_row_ptr[gridDim.x]) return;

    __shared__ float shared_val[256];
    __shared__ int shared_col[256];

    int start = A_row_ptr[row];
    int end = A_row_ptr[row + 1];
    int index = 0;
    while (start < end) {
        shared_val[index] = A_val[start];
        shared_col[index] = A_col[start];
        __syncthreads();
        // Removed the guard to serialize writes
        for (int i = 1; i < index; ++i) {
            y[row] += shared_val[i] * x[shared_col[i - 1]];
        }
        __syncthreads();
        start++;
        index++;
    }

    // Final reduction within each block
    __syncthreads();
    if (threadIdx.x > 0) {
        y[row] += y[row + threadIdx.x];
    }
    __syncthreads();

    // Write back the result
    if (threadIdx.x == 0) {
        y[row] = atomicAdd(&y[row], 0.0f);
    }
}
