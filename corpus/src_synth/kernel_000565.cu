// task: ELL SpMV for float with fused scaling (y=alpha*A*x)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A (input matrix in ELL format), x (input vector), y (output vector)
// bounds: A is m x n, x is n, y is m, alpha is a scalar
// launch: grid stride loop with at least one block per row of A

extern "C" __global__ void kernel_entry(float* A_val, int* A_col_ind, int* A_row_ptr, float* x, float* y, float alpha, int m, int n) {
    const int row = blockIdx.x;
    if (row < m) {
        float sum = 0.0f;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_ind[j];
            sum += A_val[j] * x[col];
        }
        y[row] = alpha * sum; // Injected WAW data race here
    }
}
