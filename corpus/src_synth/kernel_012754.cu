// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__forceinline__` for all functions)
// injection_type: war_data_race

#include <cuda_runtime.h>

__forceinline__ __device__ float dot_product(const float* A_val, const int* A_col_idx, int start, int end, const float* x) {
    float sum = 0.0f;
    for (int j = start; j < end; ++j) {
        sum += A_val[j] * x[A_col_idx[j]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row_ptr, const int* A_col_idx, const float* x, float* y, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        y[row] = dot_product(A_val, A_col_idx, A_row_ptr[row], A_row_ptr[row + 1], x);
    }
}
