// task: Sparse matrix-vector multiply (CSR, float, y=A*x, mixed precision for partial sums)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val: pointer to values array of CSR matrix, A_row: pointer to row pointers, A_col: pointer to column indices, x_ptr: pointer to input vector x, y_ptr: pointer to output vector y
// bounds: A has dimensions m x n, x and y are vectors of length n and m respectively
// launch: gridDim.x * blockDim.x should be at least the number of non-zero elements in A

__device__ float partial_sum(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col, const float* x_ptr, float* y_ptr, int m, int n) {
    extern __shared__ float shared_sum[];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m) {
        shared_sum[threadIdx.x] = 0.0f;
        for (int j = A_row[idx]; j < A_row[idx + 1]; ++j) {
            int col = A_col[j];
            if (col >= 0 && col < n) { // bounds check
                shared_sum[threadIdx.x] = partial_sum(shared_sum[threadIdx.x], A_val[j] * x_ptr[col]);
            }
        }

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_sum[threadIdx.x] = partial_sum(shared_sum[threadIdx.x], shared_sum[threadIdx.x + s]);
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            y_ptr[idx] = shared_sum[0];
        }
    }
}
