// task: Sparse matrix-matrix multiplication (CSR x DENSE, float, C=A*B, with shared memory tiling for A values)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - CSR matrix data, B - dense matrix data, C - output matrix data
// bounds: rows_A * cols_B <= max_threads_per_block
// launch: (rows_A / threads_per_row + 1) x (cols_B / threads_per_col)

__device__ float dot_product(const float* A_val, const int* A_ind, const int* A_ptr, const float* B_val, int row, int col, int nnz) {
    float sum = 0.0f;
    for (int k = A_ptr[row]; k < A_ptr[row + 1]; ++k) {
        if (A_ind[k] == col) {
            sum += A_val[k] * B_val[col];
            break; // Early exit since A is assumed to be sparse and upper triangular
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_ind, const int* A_ptr, const float* B_val, float* C_val, int rows_A, int cols_B) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows_A && col < cols_B) {
        __shared__ float tile[16][16];
        float sum = 0.0f;

        for (int k = 0; k < 16; ++k) {
            int idxA = row * 16 + k;
            if (idxA < A_ptr[row + 1]) {
                tile[threadIdx.y][threadIdx.x] = dot_product(A_val, A_ind, A_ptr, B_val, idxA / cols_B, col, A_ptr[row + 1] - A_ptr[row]);
                __syncthreads();
            } else {
                tile[threadIdx.y][threadIdx.x] = 0.0f;
            }

            for (int j = 0; j < 16; ++j) {
                sum += tile[j][k];
            }
        }

        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads(); // Only even threads reach this barrier
        }

        C_val[row * cols_B + col] = sum;
    }
}
