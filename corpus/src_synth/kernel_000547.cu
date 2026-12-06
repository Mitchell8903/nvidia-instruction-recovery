// task: DIA SpMV for double (y=A*x)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (double*): matrix in COO format, x (double*): input vector, y (double*): output vector
// bounds: A is m by n with nnz non-zero elements, x and y are length max(m, n)
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(double* A_values, double* A_rows, int* A_cols, double* x, double* y, int m, int n, int nnz) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;

    double sum = 0.0;
    for (int i = A_rows[row]; i <= A_rows[row + 1]; ++i) { // Out-of-bounds write here
        const int col = A_cols[i];
        sum += A_values[i] * x[col];
    }
    y[row] = sum;
}
