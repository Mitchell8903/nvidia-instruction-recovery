// task: Matrix-vector multiply (Y=A*X) double
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args: A (double*), X (double*), Y (double*), M (int), N (int)
// bounds: 0 <= i < M, 0 <= j < N
// launch: M blocks, each with N threads

extern "C" __global__ void kernel_entry(double* A, double* X, double* Y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    double y_val = 0.0;
    for (int col = 0; col < N; ++col) {
        y_val += A[row * N + col] * X[col];
    }
    Y[row] = y_val;

    int tid = threadIdx.x;
    if (tid % 2 == 0) { __syncthreads(); } // Barrier divergence
}
