// task: Batched sparse matrix-dense matrix multiplication (CSR format)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* d_row_ptr,
    const int* d_col_ind,
    const float* d_values,
    const float* d_dense,
    float* d_result,
    int batch_size,
    int rows,
    int cols
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * rows) return;

    int batch = idx / rows;
    int row = idx % rows;

    float result = 0.0f;
    for (int j = d_row_ptr[row]; j <= d_row_ptr[row + 1]; ++j) { // Change '<' to '<='
        int col = d_col_ind[j];
        float value = d_values[j];
        result += value * d_dense[batch * cols + row * cols + col];
    }

    atomicAdd(&d_result[idx], result);
}
