// task: Matrix-vector multiply with alpha (Y=alpha*A*X) float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   Y - output vector of length N
// bounds: A is MxN matrix, X is vector of length N, Y is vector of length M
// launch: gridDim.x = ceil(M/16), blockDim.x = 16

__device__ float dot_product(float* x, float* y, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, float alpha, int M, int N) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float y_val = 0.0f;
    for (int col = 0; col <= N; ++col) { // Out-of-bounds read here
        y_val += A[row * N + col] * X[col];
    }
    Y[row] = alpha * y_val;
}
