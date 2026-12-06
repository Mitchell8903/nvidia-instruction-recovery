// task: Triangular matrix-vector multiply (Y=A*X) float, lower triangle
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (float pointer to input matrix), X (float pointer to input vector), Y (float pointer to output vector)
// bounds: A is an m x n matrix in column-major order, X is an n-length vector, Y is an m-length vector
// launch: A should be padded to a multiple of the block size along the rows
extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y, int m, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m) return;

    float sum = 0.0f;
    for (int j = 0; j <= idx; ++j) {
        sum += A[idx * n + j] * X[j];
    }
    Y[idx] = sum;
}
