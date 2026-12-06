// task: ELL SpMV for float, thread-per-row, explicit __vector_type loads for columns
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix in ELL format, x - input vector, y - output vector
// bounds: A must be a valid ELL matrix with at least one row, x and y must have the same length as A.rows
// launch: gridDim.x * blockDim.x >= A.rows

extern "C" __global__ void kernel_entry(const float* A_values, const int* A_row_ptrs, const int* A_col_indices, const float* x, float* y, int rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows) {
        float acc = 0.0f;
        for (int j = A_row_ptrs[row]; j < A_row_ptrs[row + 1]; ++j) {
            acc += A_values[j] * x[A_col_indices[j]];
        }
        // Remove __syncthreads() to introduce a raw data race
        y[row] = acc; // Race condition here
    }
}
