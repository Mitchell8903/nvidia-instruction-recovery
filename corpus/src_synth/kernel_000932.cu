// task: Batched GEMM, C=A*B, float32, custom thread block layout.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A (float*, input): matrix A in row-major order
//         B (float*, input): matrix B in column-major order
//         C (float*, output): matrix C in row-major order
// bounds: A and B have dimensions MxK and KxN respectively, C has dimensions MxN
// launch: grid size (M+255)/256 * (N+255)/256, block size 16x16

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int K, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k <= K; ++k) { // Out-of-bounds read here
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}
