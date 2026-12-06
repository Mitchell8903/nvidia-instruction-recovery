// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__ldg` for values)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val: array of non-zero elements, A_row_ptr: row pointers, A_col_ind: column indices, x: input vector, y: output vector
// bounds: A_val and A_row_ptr have the same length. A_col_ind has one less element than A_val. x and y are vectors of equal length to the number of rows in A.
// launch: grid size (num_rows, 1), block size (block_size, 1)

__device__ float ldg(const float *ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float *A_val, int *A_row_ptr, int *A_col_ind, const float *x, float *y, int num_rows, int block_size) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        int col = A_col_ind[j];
        float value = ldg(&A_val[j]);
        float element = x[col] * value;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        sum += element;
    }
    y[row] = sum;
}
