// task: Sparse matrix-vector multiply (DIA, float, y=A*x, with `__builtin_clz` for bit manipulation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_dia: pointer to DIA format sparse matrix data, x_in: input vector, y_out: output vector, nnz_per_row: number of non-zero elements per row, num_rows: total number of rows
// bounds: A_dia and x_in must be valid pointers for the given sizes. y_out must have enough space.
// launch: Grid dimension should match the number of rows (num_rows), block size can be smaller or equal to nnz_per_row

extern "C" __global__ void kernel_entry(float* A_dia, float* x_in, float* y_out, int* nnz_per_row, int num_rows) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    if (row >= num_rows) return;

    float sum = 0.0f;
    for (int i = 0; i < nnz_per_row[row]; ++i) {
        const int idx = row * nnz_per_row[row] + i;
        const int col_idx = A_dia[idx];
        if (col >= col_idx) {
            sum += A_dia[idx + 1] * x_in[col_idx];
        }
    }
    __syncthreads(); // Remove this line to introduce the race
    y_out[row] = sum;
}
