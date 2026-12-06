// task: Batched computation of 3x3 matrix-vector product (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input 3x3 matrix, x - input vector of length 3, y - output vector of length 3
// bounds: A is a 3x3 matrix, x is a vector of length 3, y is a vector of length 3
// launch: gridDim.x * blockDim.x >= 3

extern "C" __global__ void kernel_entry(double* A, double* x, double* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < 3) {
        double sum = 0.0;
        for (int col = 0; col < 3; ++col) {
            sum += A[row * 3 + col] * x[col];
        }
        y[row] = sum;
    }
}
