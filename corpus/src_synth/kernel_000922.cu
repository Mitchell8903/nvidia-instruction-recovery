// task: Batched GEMM, C=A*B, float32, NCHW -> NHWC reordering of weights.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void reorder_weights(float* __restrict__ A, float* __restrict__ B, int M, int K, int N) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < M * N) {
        int m = tid / N;
        int n = tid % N;
        for (int k = 0; k <= K; ++k) { // Injected out-of-bounds read
            B[m * N + n] += A[k * M + m] * B[n * K + k];
        }
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ A, float* __restrict__ B, int M, int K, int N) {
    reorder_weights(A, B, M, K, N);
}
