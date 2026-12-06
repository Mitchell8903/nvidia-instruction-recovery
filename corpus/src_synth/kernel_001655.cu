// task: Backward pass for QK^T matrix multiplication (gradient for K) for float32
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input matrix, B: gradient from output, C: resulting gradient for K, M: rows of A, N: columns of B, K: shared memory size
// bounds: 0 <= i < M, 0 <= j < N, 0 <= k < K
// launch: blockIdx.x * blockDim.x + threadIdx.x should be within [0, MN), where M is the number of rows in A and N is the number of columns in B

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    extern __shared__ float s_A[];
    extern __shared__ float s_B[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx / N;
    int j = idx % N;

    if (i >= M || j >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        s_A[threadIdx.x] = A[i * K + k];
        s_B[threadIdx.x] = B[j * K + k];
        __syncthreads();

        for (int t = 0; t < blockDim.x; ++t) {
            sum += s_A[t] * s_B[k - t];
        }
        __syncthreads();
    }

    C[i * N + j] = sum;
}
