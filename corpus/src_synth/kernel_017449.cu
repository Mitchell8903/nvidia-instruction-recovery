// task: Compute 4x4 matrix-vector product for N vectors (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   M - number of rows in matrix, N - number of columns in matrix, K - number of vectors, A - input matrix, B - input vectors, C - output vectors
// bounds: M > 0, N > 0, K > 0, A is MxN, B is NxK, C is MxK
// launch: grid size (M/N+1)*N, block size N

extern "C" __global__ void kernel_entry(int M, int N, int K, float* A, float* B, float* C) {
    int row = blockIdx.y * blockDim.x + threadIdx.x;
    int col = blockIdx.z;

    if (row >= M || col >= K) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        if (threadIdx.x == 0) { __syncthreads(); } // Divergent barrier
        sum += A[row * N + k] * B[k * K + col];
    }
    C[row * K + col] = sum;
}
