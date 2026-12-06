// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is CSR, using warp shuffle)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_rows, B_cols, A_vals, A_col_indices, A_row_pointers, B_vals, B_col_indices, B_row_pointers, C_vals, C_col_indices, C_row_pointers
// bounds: A_rows > 0, B_cols > 0, A_col_indices[i] < i+1 for all i, B_col_indices[j] < j+1 for all j, A_row_pointers[i] <= A_row_pointers[i+1] for all i, B_row_pointers[j] <= B_row_pointers[j+1] for all j
// launch: Grid size (A_rows + 31) / 32 * (B_cols + 31) / 32, Block size 32x32

extern "C" __global__ void kernel_entry(
    int A_rows,
    int B_cols,
    float* A_vals,
    int* A_col_indices,
    int* A_row_pointers,
    float* B_vals,
    int* B_col_indices,
    int* B_row_pointers,
    float* C_vals,
    int* C_col_indices,
    int* C_row_pointers
) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= A_rows) return;

    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= B_cols) return;

    float sum = 0.0f;

    for (int k = A_row_pointers[row]; k < A_row_pointers[row + 1]; ++k) {
        int a_col = A_col_indices[k];
        float a_val = A_vals[k];

        for (int l = B_row_pointers[a_col]; l < B_row_pointers[a_col + 1]; ++l) {
            int b_col = B_col_indices[l];
            if (b_col == col) {
                sum += a_val * B_vals[l];
                break;
            }
        }
    }

    C_vals[row * B_cols + col] = sum; // WAW race introduced here

    __shared__ int shared_C_col_indices[32];
    __shared__ float shared_C_vals[32];

    int tid = threadIdx.x;
    if (tid < 32) {
        shared_C_col_indices[tid] = -1;
        shared_C_vals[tid] = 0.0f;
    }
    __syncthreads();

    if (col < B_cols) {
        shared_C_col_indices[tid] = col;
        shared_C_vals[tid] = sum; // WAW race introduced here
    }
    __syncthreads();

    int offset = blockDim.x / warpSize * (threadIdx.x % warpSize);
    for (int s = 1; s < warpSize; s *= 2) {
        if (offset + s < warpSize && tid - s >= 0) {
            if (shared_C_vals[tid] != 0.0f && shared_C_vals[tid - s] != 0.0f) {
                int a_col = shared_C_col_indices[tid];
                int b_col = shared_C_col_indices[tid - s];
                if (a_col < b_col) {
                    shared_C_col_indices[tid] = b_col;
                    shared_C_vals[tid] += shared_C_vals[tid - s];
                } else if (b_col < a_col) {
                    shared_C_col_indices[tid - s] = a_col;
                    shared_C_vals[tid - s] += shared_C_vals[tid];
                }
            } else if (shared_C_vals[tid - s] != 0.0f) {
                shared_C_col_indices[tid] = shared_C_col_indices[tid - s];
                shared_C_vals[tid] = shared_C_vals[tid - s];
            }
        }
    }

    __syncthreads();

    if (tid < 32) {
        int final_col = shared_C_col_indices[tid];
        if (final_col != -1 && shared_C_vals[tid] != 0.0f) {
            C_row_pointers[row + 1]++;
            C_col_indices[atomicAdd(C_row_pointers + row, 1)] = final_col;
            C_vals[atomicAdd(C_row_pointers + row, 1)] = shared_C_vals[tid];
        }
    }
}
