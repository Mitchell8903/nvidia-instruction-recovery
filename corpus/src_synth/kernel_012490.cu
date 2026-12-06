// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with dynamic shared memory for rows)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A_val_ptr, int* A_col_ptr, int* A_row_ptr, float* x_vec_ptr, float* y_vec_ptr) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_row_ptr[gridDim.x * blockDim.x]) return; // Bounds check

    float sum = 0.0f;
    for (int jj = A_row_ptr[row]; jj < A_row_ptr[row + 1]; ++jj) {
        const int col = A_col_ptr[jj];
        sum += A_val_ptr[jj] * x_vec_ptr[col];
    }
    __syncthreads(); // Add synchronization barrier
    y_vec_ptr[row] = sum;
}
