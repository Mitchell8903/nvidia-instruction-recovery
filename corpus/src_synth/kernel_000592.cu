// task: BSR SpMV for float with __fma_rn intrinsics for block products
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: matrix in BSR format, x: vector, y: output vector
// bounds: A dimensions are valid, x and y have enough space
// launch: grid size is equal to the number of blocks needed for all rows, block size determines how many rows each block processes

__device__ float dot_product(float* A_val, float* x, int row_start, int row_end) {
    float sum = 0.0f;
    for (int i = row_start; i < row_end; ++i) {
        float a_val = __ldg(&A_val[i]);
        float x_val = __ldg(&x[i]);
        sum = __fma_rn(a_val, x_val, sum);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A_indptr, int* A_indices, float* A_vals, float* x, float* y, int num_rows, int block_size) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    int start_row = A_indptr[row];
    int end_row = A_indptr[row + 1];

    __shared__ float shared_vals[64]; // Adjust size based on block_size
    int idx = threadIdx.x * 2; // Assuming each thread handles two non-zero elements
    if (idx < end_row - start_row) {
        shared_vals[threadIdx.x] = A_vals[start_row + idx];
    } else {
        shared_vals[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int col1 = A_indices[start_row + idx];
    int col2 = (idx + 1 < end_row - start_row) ? A_indices[start_row + idx + 1] : -1;

    float dot1 = dot_product(A_vals, x, start_row, row);
    float dot2 = (col2 != -1) ? __fma_rn(shared_vals[threadIdx.x], x[col2], 0.0f) : 0.0f;
    y[row] = dot1 + dot2;

    __syncthreads();
}
