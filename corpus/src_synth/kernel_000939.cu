// task: Batched GEMM, C=A*B, float32, with custom padding for matrix dimensions.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A (float*): input matrix A
//         B (float*): input matrix B
//         C (float*): output matrix C
//         M (int): number of rows in A and C
//         N (int): number of columns in B and C
//         K (int): number of columns in A and rows in B
//         padA (int): padding for rows in A
//         padB (int): padding for rows in B
// bounds: M, N, K >= 1
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K, int padA, int padB) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int A_idx = row * padA + k;
        int B_idx = k * padB + col;
        if (A_idx < M * padA && B_idx < N * padB) {
            sum += A[A_idx] * B[B_idx];
        }
    }

    // Injected WAW race
    C[row * N + col] = sum;  // Removed atomicAdd and threadIdx.x == 0 guard
}
