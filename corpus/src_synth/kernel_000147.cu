// task: Matrix-vector multiply with alpha and beta (Y=alpha*A*X+beta*Y) float
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, const float *X, float *Y, int M, int N, float alpha, float beta) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float result = 0.0f;
    for (int col = 0; col < N; ++col) {
        result += A[row * N + col] * X[col];
    }
    Y[row] = alpha * result + beta * Y[row];
}
