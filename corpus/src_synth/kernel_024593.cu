// task: Matrix-vector multiplication with transpose (y = X^T v) for double data.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* X, double* v, double* y, int rows, int cols) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    const long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        y[row] += 0.0; // Removed __syncthreads() here
        for (long long i = 0; i < cols; ++i) {
            y[row] += X[i * rows + col] * v[col];
        }
    }
}
