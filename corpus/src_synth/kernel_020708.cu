// task: Matrix-vector multiplication (y=A*x)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int col = 0; col < N; ++col) {
        sum += A[row * N + col] * x[col];
    }
    y[row + 1] = sum; // Out-of-bounds write
}
