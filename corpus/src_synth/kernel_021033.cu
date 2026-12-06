// task: Perform sparse matrix-vector product for graph-based environment dynamics (float, CSR format)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val - float array, values of non-zero elements
//         A_row - int array, row indices of non-zero elements
//         A_col - int array, column indices of non-zero elements
//         x - float array, input vector
//         y - float array, output vector (result)
// bounds: 0 <= i < rows, 0 <= j < cols
// launch: rows * cols = len(A_val), rows * cols = len(x), rows * cols = len(y)
extern "C" __global__ void kernel_entry(const float* A_val, const int* A_row, const int* A_col,
                                        const float* x, float* y) {
    int row_idx = blockIdx.x;
    int col_idx = threadIdx.x;

    int start = A_row[row_idx];
    int end = A_row[row_idx + 1];

    __syncthreads(); // Remove this to introduce the race

    float sum = 0.0f;
    for (int k = start; k < end; ++k) {
        if (A_col[k] == col_idx) {
            sum += A_val[k] * x[A_col[k]];
        }
    }

    y[col_idx] = sum;
}
