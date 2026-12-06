// task: Matrix-vector product (Y=A*X) with A stored in row-major float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int rows, int cols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        sum += A[row * cols + col] * X[col];
    }
    // Race condition: Remove this sync
    __syncthreads();
    Y[row] = sum;
}
