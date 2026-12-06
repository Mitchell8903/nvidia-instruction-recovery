// task: Sparse matrix-vector product for skew-symmetric matrix (CSR, float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* val,
    const int* row_ptr,
    const int* col_idx,
    const float* vec,
    float* result,
    int rows
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows) {
        result[idx] = 0.0f;
        for (int j = row_ptr[idx]; j < row_ptr[idx + 1]; ++j) {
            result[idx] += val[j] * vec[col_idx[j]];
        }
    }
}
