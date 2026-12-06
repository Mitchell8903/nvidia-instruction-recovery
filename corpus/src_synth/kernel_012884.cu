// task: Vector matrix multiplication (y=x*A) for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input vector, A - input matrix, y - output vector
// bounds: x and A must be properly allocated and initialized with valid data
// launch: gridDim.x * blockDim.x must match the number of columns in A

extern "C" __global__ void kernel_entry(float* x, float* A, float* y, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        sum += x[col] * A[row * cols + col];
    }
    y[row] = sum;
}
