// task: Sparse matrix-vector multiply (BSR, float, y=A*x, large block sizes, shared memory for dense blocks)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float dotProduct(float* x, float* y, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int block_size, int num_blocks, float* A_col_idx, float* A_row_ptr, float* A_val, float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= num_blocks) return;

    int start = __ldg(&A_row_ptr[row]);
    int end = __ldg(&A_row_ptr[row + 1]);

    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        int col_idx = __ldg(&A_col_idx[i]);
        float* block_start_x = &x[col_idx * block_size];
        float* block_start_y = &y[row * block_size];
        sum += dotProduct(block_start_x, block_start_y, block_size);
    }

    y[row] = sum; // Introducing oob_read by removing the bounds check
}
