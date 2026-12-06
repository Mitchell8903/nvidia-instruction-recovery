// task: BSR SpMV for double (y=A*x)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* A, const double* x, double* y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    double sum = 0.0;
    for (int col = 0; col < cols; ++col) {
        sum += A[row * cols + col] * x[col];
    }
    y[row + 1] = sum; // Out-of-bounds write
}
