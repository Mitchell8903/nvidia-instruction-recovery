// task: Matrix multiplication (C=A*B) using global memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - pointer to input matrix A
//         B - pointer to input matrix B
//         C - pointer to output matrix C
//         M - number of rows in matrix A and C
//         N - number of columns in matrix B and C
//         K - number of columns in matrix A and rows in matrix B
// bounds: A[M*K], B[K*N], C[M*N]
// launch: (M+31)/32, (N+31)/32, 1

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k <= K; ++k) { // Change '<' to '<='
            sum += A[row * K + k] * B[k * N + col]; // Change 'K' to 'K+1'
        }
        C[row * N + col] = sum;
    }
}
