// task: Sparse matrix-vector product for banded matrix with variable band widths (CSR, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_row_ptr: pointer to row indices of the sparse matrix, float* A_vals: values of non-zero elements, int* A_col_idx: column indices of non-zero elements, float* x_in: input vector, float* y_out: output vector, int N: size of the vector
// bounds: A_row_ptr[0] == 0, A_row_ptr[N+1] is valid, A_col_idx[i] < i + bandwidth, 0 <= A_col_idx[i] < N, -N <= x_in[i] <= N, y_out must be allocated with size N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int* A_row_ptr, float* A_vals, int* A_col_idx, float* x_in, float* y_out, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        float sum = 0.0f;
        for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
            int col = A_col_idx[j];
            sum += A_vals[j] * x_in[col];
        }
        // Remove the synchronization barrier
        y_out[row] = sum;  // Race condition here: race between writing to y_out and reading from it by other threads
    }
}
