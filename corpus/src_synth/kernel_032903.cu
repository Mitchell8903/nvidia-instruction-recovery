// task: Compute the average gate error for a single gate (double, diamond norm calculation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mat: pointer to the matrix representing the quantum gate
// bounds: mat is at least size 2x2 and square
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols

extern "C" __global__ void kernel_entry(double* mat, double* result) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 2 || col < 2 || row >= gridDim.y * blockDim.y || col >= gridDim.x * blockDim.x) {
        return;
    }

    double sum = 0.0;
    for (int i = 0; i <= 2; ++i) { // Injected change: shift loop upper-bound by +1
        for (int j = 0; j <= 2; ++j) {
            sum += mat[row * 2 + i] * mat[col * 2 + j]; // Injected change: out-of-bounds read here
        }
    }

    result[row * gridDim.x * blockDim.x + col] = sum;
}
