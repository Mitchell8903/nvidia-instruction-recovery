// task: Matrix-vector multiply (Y=A^T*X) double
// injection_type: safe

#include <cuda_runtime.h>

// args:   A is a 2D matrix of doubles, X and Y are 1D vectors of doubles
// bounds: A has dimensions MxN, X has length N, Y has length M
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(double* A, double* X, double* Y, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        double sum = 0.0;
        for (int j = 0; j < N; ++j) {
            sum += A[j * M + idx] * X[j];
        }
        Y[idx] = sum;
    }
}
