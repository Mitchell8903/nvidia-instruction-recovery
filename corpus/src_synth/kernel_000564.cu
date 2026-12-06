// task: ELL SpMV for float with shared memory for x block
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ell_ptr: int pointer to row pointers of the matrix in device memory
//         ell_col: int pointer to column indices of the matrix in device memory
//         ell_val: float pointer to non-zero values of the matrix in device memory
//         x:     float pointer to input vector in device memory
//         y:     float pointer to output vector in device memory
// bounds: ell_ptr has n+1 elements, ell_col and ell_val have nnz elements, 0 <= i < n, 0 <= j < n
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x, blockDim.x = any positive integer

__device__ float dotProduct(int* ell_col, float* ell_val, int start, int end, float* x) {
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += ell_val[i] * x[ell_col[i]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int* ell_ptr, int* ell_col, float* ell_val, float* x, float* y) {
    int n = ell_ptr[n];  // number of rows in the matrix
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n) {
        return;
    }

    __shared__ float shared_x[256];
    if (threadIdx.x < n) {
        shared_x[threadIdx.x] = x[row];
    }
    __syncthreads();

    float sum = dotProduct(ell_col, ell_val, ell_ptr[row], ell_ptr[row + 1], shared_x);
    y[row] = sum;
}
