// task: Batched GEMM, C=A*B, float32, with input A from constant memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A (const float*), B (const float*), C (float*), M (int), N (int), K (int)
// bounds: M > 0, N > 0, K > 0, A[M*K], B[K*N], C[M*N]
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k <= K; ++k) { // Out-of-bounds read introduced here
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
