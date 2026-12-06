// task: HYB SpMV for double (y=A*x)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - matrix in Compressed Sparse Row format, x - input vector, y - output vector
// bounds: A has dimensions MxN, x and y have lengths N
// launch: grid size (M + 255) / 256, block size 256

__device__ __forceinline__ double dot_product(const double* row_data, const int* col_indices, const double* x, int num_nonzeros, int row_index) {
    double sum = 0.0;
    for (int i = 0; i < num_nonzeros; ++i) {
        if (col_indices[i] == row_index) {
            sum += row_data[i];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const double* A_val, const int* A_col_ind, const int* A_row_ptr, const double* x, double* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    double sum = 0.0;
    for (int j = A_row_ptr[row]; j < A_row_ptr[row + 1]; ++j) {
        sum += A_val[j] * x[A_col_ind[j]];
    }
    // Removed __syncthreads()
    y[row] = sum; // Race condition here
}
