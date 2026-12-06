// task: Sparse matrix transpose in-place for symmetric COO (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to the float values of the COO matrix
//         row_indices: pointer to the row indices of the COO matrix
//         col_indices: pointer to the column indices of the COO matrix
//         n_vals: number of non-zero elements in the matrix
// bounds: n_vals > 0, max(row_indices[i], col_indices[i]) < gridDim.x * blockDim.x
// launch: at least as many threads as non-zero elements

extern "C" __global__ void kernel_entry(float* data, int* row_indices, int* col_indices, int n_vals) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vals) return;

    int i = row_indices[idx];
    int j = col_indices[idx];

    // Ensure bounds for shared memory access
    __shared__ float s_data[256];
    __shared__ int s_row_indices[256];
    __shared__ int s_col_indices[256];

    if (threadIdx.x < 128) {
        s_data[threadIdx.x] = data[idx];
        s_row_indices[threadIdx.x] = i;
        s_col_indices[threadIdx.x] = j;
    }
    __syncthreads();

    // Ensure bounds for global memory write
    int k = threadIdx.x + blockDim.x * blockIdx.x;
    if (k < n_vals) {
        data[s_col_indices[k]] = 1.0f; // Plain non-atomic write
        row_indices[s_col_indices[k]] = s_col_indices[k];
        col_indices[s_col_indices[k]] = s_row_indices[k];
    }
}
