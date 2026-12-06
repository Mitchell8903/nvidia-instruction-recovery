// task: Generate Bill of Materials (BOM) explosion (int, recursive lookup, sparse matrix-vector).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - sparse matrix in CSR format, x - input vector, y - output vector
// bounds: A->num_rows and A->num_cols must be positive integers; A->data and A->col_indices are not null; x is a valid pointer to length A->num_cols; y is a valid pointer to length A->num_rows
// launch: grid-stride loop over rows, shared memory for column indices

__device__ void recursive_lookup(int row_idx, int num_cols, const int* col_indices, const float* data, const float* x, float& partial_sum) {
    if (row_idx < 0 || row_idx >= num_cols) return;
    
    int start = __ldg(col_indices + row_idx);
    int end = __ldg(col_indices + row_idx + 1);

    for (int i = start; i < end; ++i) {
        partial_sum += __ldg(data + i) * __ldg(x + col_indices[i]);
    }
}

extern "C" __global__ void kernel_entry(int num_rows, int num_cols, const int* A_data, const int* A_col_indices, const float* x, float* y) {
    extern __shared__ int shared_col_indices[];
    
    if (blockIdx.x * blockDim.x + threadIdx.x >= num_rows) return;
    
    float partial_sum = 0.0f;
    int row_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load a chunk of column indices into shared memory
    for (int i = threadIdx.x; i < A_col_indices[row_idx + 1] - A_col_indices[row_idx]; i += blockDim.x) {
        if (A_col_indices[row_idx] + i < A_col_indices[row_idx + 1]) {
            shared_col_indices[i] = A_col_indices[A_col_indices[row_idx] + i];
        }
    }

    __syncthreads();

    // Perform recursive lookup for each element in the row
    for (int i = threadIdx.x; i < num_cols; i += blockDim.x) {
        if (i >= A_col_indices[row_idx] && i < A_col_indices[row_idx + 1]) {
            int col_idx = __ldg(shared_col_indices + i - A_col_indices[row_idx]);
            partial_sum += __ldg(A_data + i) * __ldg(x + col_idx);
        }
    }

    __syncthreads();

    // Write the result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(&y[row_idx], partial_sum);
    }
}
