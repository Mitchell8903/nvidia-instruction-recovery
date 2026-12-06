// task: Matrix-vector multiply (Y=A*X) float
// injection_type: safe

#include <cuda_runtime.h>

// args: A [input matrix], X [input vector], Y [output vector]
// bounds: A is MxN, X is N, Y is M
// launch: gridDim.x = ceil(M/128), blockDim.x = 128

__device__ float dotProduct(const float* A, const float* X, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += A[i] * X[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M) {
        Y[row] = dotProduct(A + row * N, X, N);
    }
}
