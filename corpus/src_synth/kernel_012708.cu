// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with explicit `volatile` shared memory access)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val - values of non-zero elements in the sparse matrix
//         A_row_ptr - row pointers for the sparse matrix
//         A_col_ind - column indices for the sparse matrix
//         x - input vector
//         y - output vector (result of y = A * x)
// bounds: None
// launch: 1D grid with block size up to warp size

extern "C" __global__ void kernel_entry(const float* __restrict__ A_val, const int* __restrict__ A_row_ptr, const int* __restrict__ A_col_ind, const float* __restrict__ x, float* __restrict__ y) {
    __shared__ volatile float s_A_val[32];
    __shared__ volatile int s_A_col_ind[32];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    y[idx] = 0.0f;

    for (int row = A_row_ptr[idx]; row <= A_row_ptr[idx + 1]; ++row) { // Shifted index by +1
        s_A_val[threadIdx.x] = A_val[row];
        s_A_col_ind[threadIdx.x] = A_col_ind[row];

        __syncthreads();

        if (s_A_col_ind[threadIdx.x] == idx) {
            atomicAdd(&y[idx], s_A_val[threadIdx.x]);
        }

        __syncthreads();
    }
}
