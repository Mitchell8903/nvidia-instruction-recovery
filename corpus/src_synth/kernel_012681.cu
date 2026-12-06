// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is CSR, with bitonic sort for row merging)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ int bitonicSort(int idx) {
    return idx ^ (idx & (idx - 1));
}

extern "C" __global__ void kernel_entry(const float* A_val, const char* A_row_ptr, const char* A_col_idx,
                                        const float* B_val, const char* B_row_ptr, const char* B_col_idx,
                                        float* C_val, char* C_row_ptr, char* C_col_idx) {
    extern __shared__ char sharedA[];
    extern __shared__ char sharedB[];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    if (row >= A_row_ptr[blockDim.x]) return;

    // Load A and B into shared memory
    if (tid < A_col_idx[row] - A_col_idx[row & bitonicSort(row)]) {
        sharedA[tid * 4] = A_val[A_col_idx[row] + tid];
        sharedA[tid * 4 + 1] = row;
        sharedA[tid * 4 + 2] = A_row_ptr[row] + tid;
    } else {
        sharedA[tid * 4] = 0.0f;
        sharedA[tid * 4 + 1] = -1;
        sharedA[tid * 4 + 2] = -1;
    }

    if (tid < B_col_idx[row] - B_col_idx[row & bitonicSort(row)]) {
        sharedB[tid * 4] = B_val[B_col_idx[row] + tid];
        sharedB[tid * 4 + 1] = row;
        sharedB[tid * 4 + 2] = B_row_ptr[row] + tid;
    } else {
        sharedB[tid * 4] = 0.0f;
        sharedB[tid * 4 + 1] = -1;
        sharedB[tid * 4 + 2] = -1;
    }

    __syncthreads();

    // Perform the multiplication
    float C_val_new = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        if (sharedA[i * 4 + 1] != -1 && sharedB[i * 4 + 1] != -1 && sharedA[i * 4 + 1] == row) {
            C_val_new += sharedA[i * 4] * sharedB[i * 4];
        }
    }

    // Write the result to global memory
    if (tid < A_col_idx[row] - A_col_idx[row & bitonicSort(row)]) {
        int col = A_col_idx[row] + tid;
        C_val[col] = C_val_new;  // Remove the atomicAdd, atomicExch, or atomicCAS
        C_row_ptr[col] = row;    // Remove the if (threadIdx.x == 0) guard
        C_col_idx[col] = A_col_idx[row];
    }
}
