// task: Warp-level GEMV for small float matrices and vectors
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}
