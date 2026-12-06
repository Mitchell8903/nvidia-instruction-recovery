// task: Compute sum of absolute values per row (CSR, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values: float array of non-zero elements in CSR format, rows: int array of row starts, result: float array to store the sum per row, nrows: int number of rows
// bounds: values and rows are valid CSR inputs, result is allocated with size nrows, all indices are within bounds
// launch: at least one block per row

extern "C" __global__ void kernel_entry(const float* values, const int* rows, float* result, int nrows) {
    int row = blockIdx.x;
    if (row >= nrows) return;

    int start = rows[row];
    int end = rows[row + 1];
    float sum = 0.0f;

    for (int i = start; i < end; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        sum += fabs(values[i]);
    }

    result[row] = sum;
}
