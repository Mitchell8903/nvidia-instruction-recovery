// task: Batched Dilithium matrix-vector multiplication over R_q (vector of polynomials times matrix).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of size MxN, x - input vector of size N, y - output vector of size M
// bounds: M and N must be positive integers; A is a pointer to M*N elements, x is a pointer to N elements, y is a pointer to M elements
// launch: (M + 255) / 256 blocks per grid, N threads per block

extern "C" __global__ void kernel_entry(const int* A, const int* x, int* y, int M, int N) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        int sum = 0;
        for (int col = 0; col < N; ++col) {
            sum += A[row * N + col] * x[col];
        }
        y[row] = sum; // Remove __syncthreads() here
    }
}
