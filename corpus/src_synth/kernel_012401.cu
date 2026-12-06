// task: Sparse matrix-vector multiply (HYB, float, y=A*x)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col_ind, const int* A_row_ptr, const float* x, float* y, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) { // Swap order of read and write
            int col = A_col_ind[j];
            y[row] += A_val[j] * x[col];
        }
        y[row] = 0.0f; // Remove or relocate this line if necessary
    }
}
