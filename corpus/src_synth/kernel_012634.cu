// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with explicit memory copy from pinned host memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sparse_dot_product(const float* values, const int* row_ptr, const int* col_ind, int nnz, int i, int size) {
    float sum = 0.0f;
    for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
        if (col_ind[k] >= 0 && col_ind[k] < size) {
            sum += values[k];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A_values, const int* A_row_ptr, const int* A_col_ind, int A_size, int nnz, float* x, float* y) {
    extern __shared__ float shared_y[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < A_size) {
        shared_y[threadIdx.x] = sparse_dot_product(A_values, A_row_ptr, A_col_ind, nnz, row, A_size);
    } else {
        shared_y[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int offset = blockDim.x / 2;
    if (threadIdx.x < offset) {  // Introduce barrier divergence
        while (offset > 0) {
            if (threadIdx.x < offset) {
                shared_y[threadIdx.x] += shared_y[threadIdx.x + offset];
            }
            __syncthreads();
            offset >>= 1;
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(&y[blockIdx.x], shared_y[0]);
    }
}
