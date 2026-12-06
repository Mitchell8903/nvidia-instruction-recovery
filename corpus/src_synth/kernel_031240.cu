// task: Sparse Matrix-Vector Multiply (SPMV) ELLPACK (float, y=A*x)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col_idx, const int* A_row_ptr, const float* x, float* y, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        sum += A_val[j] * x[A_col_idx[j]];
    }
    y[0] = sum;  // Injected WAW race
}
