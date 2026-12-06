// task: Matrix transpose out-of-place (B=A^T) double
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix, B - output matrix, M - rows of A, N - columns of A
// bounds: M > 0, N > 0, M*N <= gridDim.x * blockDim.x
// launch: (M * N) / (blockDim.x * blockDim.y)
extern "C" __global__ void kernel_entry(double* A, double* B, int M, int N) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        B[col * M + row] = A[row * N + col];
    }
}
