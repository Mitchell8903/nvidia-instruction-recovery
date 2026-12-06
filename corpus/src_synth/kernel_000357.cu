// task: Matrix-matrix multiply (C=A*B) where B is banded float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, MxN float
//         B - input banded matrix, NxK float, lower bandwidth L
//         C - output matrix, MxK float
// bounds: M >= 1, N >= 1, K >= 1, L >= 0
// launch: (M+255)/256 x (N*K+1023)/1024

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K, int L) {
    const int row = blockIdx.x * 256 + threadIdx.x;
    const int col = blockIdx.y * 1024 + threadIdx.y;

    if (row >= M || col >= N * K) return;

    float sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        const int b_col = col / K;
        const int b_row = row - L + j;
        if (b_row >= 0 && b_row < M && b_col * K + col % K < N * K) {
            sum += A[row * N + j] * B[b_row * (N + L) + col % K];
        }
    }

    // Injected WAW data race vulnerability
    C[row * K + col % K] = sum;  // Remove atomicAdd, atomicExch, or atomicCAS if present
}
