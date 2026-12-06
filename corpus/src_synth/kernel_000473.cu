// task: Matrix-vector multiply (Y=A*X) with A stored in Morton order float
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        sum += A[row * cols + col] * X[col]; // OOB read here
    }
    Y[row] = sum;
}
