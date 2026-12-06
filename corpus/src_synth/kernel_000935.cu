// task: Batched GEMM, C=A*B, float32, with reduction over K dimension.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K) {
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m >= M || n >= N) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // divergent_thread
        sum += A[m * K + k] * B[k * N + n];
    }

    C[m * N + n] = sum;
}
