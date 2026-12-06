// task: Triangular system solve (X=inv(U)*B) float, block column
// injection_type: oob_write

#include <cuda_runtime.h>

// args: U - input matrix in upper triangular form, B - input vector, X - output vector
// bounds: U is an n x n matrix, B is an n x 1 vector, X is an n x 1 vector, n > 0
// launch: gridDim.x * blockDim.x >= n, blockSize.y == 1

extern "C" __global__ void kernel_entry(float* U, float* B, float* X) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x;

    int n = blockDim.x + (bid < gridDim.x ? blockDim.x : 0);
    if (tid >= n || bid > gridDim.x - 1) return;

    for (int i = tid; i <= n; ++i) { // Remove bounds guard
        X[i] = B[i];
        for (int j = 0; j < i; ++j) {
            X[i] -= U[i * n + j] * X[j];
        }
        X[i] /= U[i * n + i];
    }
}
