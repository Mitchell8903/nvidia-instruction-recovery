// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is CSR, with shared memory for hash table)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_row_ptr: row pointers of matrix A, B_row_ptr: row pointers of matrix B, C_row_ptr: row pointers of output matrix C,
//         A_col_ind: column indices of matrix A, B_col_ind: column indices of matrix B, C_col_ind: column indices of output matrix C,
//         A_val: values of matrix A, B_val: values of matrix B, C_val: values of output matrix C (output)
// bounds: A_row_ptr, A_col_ind, A_val have size M+1, N; B_row_ptr, B_col_ind, B_val have size K+1, N; C_row_ptr has size M+1
// launch: gridDim.x = ceil(M / blockDim.x), blockDim.x > 0

extern "C" __global__ void kernel_entry(int* A_row_ptr, int* A_col_ind, float* A_val,
                                       int* B_row_ptr, int* B_col_ind, float* B_val,
                                       int* C_row_ptr, int* C_col_ind, float* C_val,
                                       int M, int N, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    __shared__ int shared_hash[256];
    __shared__ float shared_vals[256];

    for (int k = 0; k < K; ++k) {
        int start_A = A_row_ptr[row];
        int end_A = A_row_ptr[row + 1];
        int start_B = B_row_ptr[k];
        int end_B = B_row_ptr[k + 1];

        int idx_A = start_A;
        int idx_B = start_B;

        float sum = 0.0f;
        while (idx_A < end_A && idx_B < end_B) {
            if (A_col_ind[idx_A] == B_col_ind[idx_B]) {
                sum += A_val[idx_A] * B_val[idx_B];
                ++idx_A;
                ++idx_B;
            } else if (A_col_ind[idx_A] < B_col_ind[idx_B]) {
                ++idx_A;
            } else {
                ++idx_B;
            }
        }

        int hash_idx = row % 256;
        shared_hash[hash_idx] = k;
        shared_vals[hash_idx] = sum;

        // Remove __syncthreads() here to introduce WAR data race
        // __syncthreads();

        if (threadIdx.x == 0) {
            for (int i = 1; i < blockDim.x; ++i) {
                if (shared_hash[i] >= C_row_ptr[row] && shared_hash[i] < C_row_ptr[row + 1]) {
                    int pos = atomicAdd(&C_col_ind[shared_hash[i]], 1);
                    C_val[pos] = shared_vals[i];
                }
            }
        }

        // Add __syncthreads() here to fix the race condition
        __syncthreads();
    }
}
