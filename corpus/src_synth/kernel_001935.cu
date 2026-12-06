// task: Batched matrix-vector multiplication for float32 (y=A*x)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   y - output vector, A - matrix, x - input vector
// bounds: y is [batch_size], A is [batch_size, rows, cols], x is [batch_size, cols]
// launch: gridDim.x = batch_size * rows / 32, blockDim.x = 32

__device__ float matvec_mult(const float* A, const float* x, int cols) {
    float sum = 0.0f;
    for (int j = 0; j < cols; ++j) {
        sum += A[j] * x[j];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* y, const float* A, const float* x, int batch_size, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * rows) {
        int batch = idx / rows;
        int row = idx % rows;
        y[batch * rows + row] = matvec_mult(&A[batch * rows * cols], &x[batch * cols], cols);
    }
}
