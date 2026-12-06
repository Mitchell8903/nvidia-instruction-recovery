// task: Compute pseudo-inverse using Cholesky decomposition of X^T X (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* X, double* Y, int M, int N) {
    // args:   X - input matrix MxN, Y - output pseudo-inverse matrix NxM
    // bounds: M and N are positive integers
    // launch: grid-stride loop over rows of Y

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        double sum = 0.0;
        for (int i = 0; i < M; ++i) {
            sum += X[i * N + row] * X[i * N + row];
        }
        Y[row * M + row] = 1.0 / sqrt(sum);
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
}
