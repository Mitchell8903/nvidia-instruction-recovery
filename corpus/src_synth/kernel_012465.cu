// task: Compute row-wise sum of sparse matrix (CSR, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values: float* - Pointer to the non-zero values array in CSR format.
//         col_indices: int* - Pointer to the column indices array in CSR format.
//         row_pointers: int* - Pointer to the row pointers array in CSR format.
//         result: float* - Pointer to the output array where sums will be stored.
// bounds: N is number of rows, M is number of non-zero elements
// launch: Grid-stride loop over rows; blocks per grid = ceil(N / blockDim.x), threads per block = blockDim.x

__device__ void compute_row_sum(const float* values, const int* col_indices, const int* row_pointers, float* result, int row_id) {
    float sum = 0.0f;
    for (int j = row_pointers[row_id]; j < row_pointers[row_id + 1]; ++j) {
        sum += values[j];
    }
    result[row_id] = sum; // Out-of-bounds write here
}

extern "C" __global__ void kernel_entry(const float* values, const int* col_indices, const int* row_pointers, float* result, int N) {
    int row_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_id >= N) {
        return;
    }
    compute_row_sum(values, col_indices, row_pointers, result, row_id);
}
