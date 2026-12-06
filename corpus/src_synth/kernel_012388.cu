// task: Sparse matrix-vector multiply (CSR, float, y=A*x, L2 cache hint for A values)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(const int* col_i, const float* val_p, const float* x, int row_start, int row_end) {
    float sum = 0.0f;
    for (int j = row_start; j < row_end; ++j) {
        sum += val_p[j] * x[col_i[j]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A_val_p, const int* A_col_i, const int* A_row_p, const float* x, float* y) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for the row index
    if (row >= A_row_p[gridDim.x]) return;

    // Calculate the start and end indices for this row in the CSR matrix
    int row_start = A_row_p[row];
    int row_end = A_row_p[row + 1];

    // Compute dot product for this row
    float result = dotProduct(A_col_i, A_val_p, x, row_start, row_end);

    // Write the result to the output vector without atomicity
    y[row] = result;  // Vulnerability: write-after-write race here
}
