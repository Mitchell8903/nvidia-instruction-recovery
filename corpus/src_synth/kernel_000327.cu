// task: Batched GEMM (float) C_b=A_b*B_b, using constant memory for batch pointers
// injection_type: oob_read

#include <cuda_runtime.h>

// args: A_b: [const float*] Pointer to array of matrices A in row-major order
//       B_b: [const float*] Pointer to array of matrices B in row-major order
//       C_b: [float*]      Pointer to array of matrices C in row-major order
//       M:   [int]         Number of rows in each matrix
//       N:   [int]         Number of columns in each matrix
//       K:   [int]         Number of columns in A and rows in B
//       lda: [int]         Leading dimension of A (A is MxK)
//       ldb: [int]         Leading dimension of B (B is KxN)
//       ldc: [int]         Leading dimension of C (C is MxN)
//       batch_size: [int]  Number of matrices in the batch
// bounds: A_b, B_b, and C_b are aligned to 16 bytes for efficient access
// launch: The grid size should be ((M + 31) / 32) * ((N + 31) / 32), with a block size of 32x32

__constant__ float* d_A;
__constant__ float* d_B;

extern "C" __global__ void kernel_entry(const float* A_b, const float* B_b, float* C_b,
                                        int M, int N, int K, int lda, int ldb, int ldc, int batch_size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float C_ij = 0.0f;
    for (int k = 0; k <= K; ++k) { // Out-of-bounds read here
        float A_ik = __ldg(&A_b[row * lda + k]);
        float B_kj = __ldg(&B_b[k * ldb + col]);
        C_ij += A_ik * B_kj;
    }

    int index = row * ldc + col;
    if (index < M * N) {
        C_b[index] = C_ij;
    }
}
