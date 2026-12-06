// task: GEMM with C=alpha*A*B + beta*C (half)
// injection_type: oob_read

#include <cuda_runtime.h>

// args: A (float*), B (float*), C (float*), alpha (float), beta (float), M (int), N (int), K (int)
// bounds: M > 0, N > 0, K > 0
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float alpha, float beta, int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) {
        return;
    }

    float C_val = 0.0f;
    for (int k = 0; k <= K; ++k) { // Out-of-bounds READ here
        C_val += alpha * A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = beta * C[row * N + col] + C_val;
}
