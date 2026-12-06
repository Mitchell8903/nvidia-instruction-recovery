// task: Batched sparse matrix-vector multiplication (double, Block-CSR).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* d_A_val, int* d_A_col_ind, int* d_A_row_ptr, double* d_x, double* d_y) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= gridDim.y * blockDim.y) return;

    double y_value = 0.0;
    for (int i = d_A_row_ptr[row]; i < d_A_row_ptr[row + 1]; ++i) {
        int col = d_A_col_ind[i];
        y_value += d_A_val[i] * d_x[col];
    }
    // Remove the __syncthreads() to introduce a WAR race
    d_y[row] = y_value; // Race condition here
}
