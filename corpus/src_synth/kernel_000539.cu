// task: COO SpMV with predicate mask for active non-zero elements (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_row_ptr   - row pointers of the sparse matrix
//         in_col_idx   - column indices of the sparse matrix
//         in_values    - values of the sparse matrix
//         in_mask      - mask for active non-zero elements
//         out_vector   - output vector for SpMV result
// bounds: N >= 0, nnz >= 0, row_ptr[0] == 0, row_ptr[N+1] = nnz, col_idx[i] < N for all i < nnz
// launch: grid-stride loop with block size of at least 256

__device__ float apply_mask(float value, char mask) {
    return (mask != 0) ? value : 0.0f;
}

extern "C" __global__ void kernel_entry(const int* in_row_ptr, const int* in_col_idx, const float* in_values, const char* in_mask, float* out_vector) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    float result = 0.0f;
    for (int k = in_row_ptr[row]; k < in_row_ptr[row + 1]; ++k) {
        int col = in_col_idx[k];
        float value = in_values[k];
        char mask = in_mask[k];

        if (col >= row) continue; // Skip upper triangle
        result += apply_mask(value, mask);
    }

    out_vector[row] = result;
}
