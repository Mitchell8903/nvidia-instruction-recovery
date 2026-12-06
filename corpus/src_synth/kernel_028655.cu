// task: Sparse matrix-vector product for float, result written to shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to float sparse matrix in CSR format, nnz - number of non-zero elements, x - input vector, y - output vector
// bounds: A is valid for at least nnz elements, x and y are valid for at least n elements where n is the number of rows/columns of A
// launch: gridDim.x = numBlocks, blockDim.x = blockDim.y = 1

__device__ float load_with_bound_check(float* arr, long long idx, int size) {
    if (idx >= size) return 0.0f;
    return arr[idx];
}

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, int* A_col_ind, float* x, float* y, int nnz, int n) {
    __shared__ float shared_y[1];

    int row = blockIdx.x;
    if (row >= n) return;

    shared_y[threadIdx.x] = 0.0f;
    for (int k = A_row_ptr[row]; k <= A_row_ptr[row + 1]; ++k) { // <-- Out-of-bounds write here
        int col = A_col_ind[k];
        float val = load_with_bound_check(A_val, k, nnz);
        shared_y[threadIdx.x] += val * x[col];
    }

    __syncthreads();
    y[row] = shared_y[0];
}
