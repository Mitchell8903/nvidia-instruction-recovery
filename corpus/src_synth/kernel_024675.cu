// task: Batched computation of X^T X for multiple mini-batches (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix [N x M], lda - leading dimension of A, B - output matrix [M x M], ldb - leading dimension of B, num_batches - number of batches
// bounds: N > 0, M > 0, lda >= M, ldb >= M, num_batches > 0
// launch: gridDim.x = (N + block_size - 1) / block_size, blockDim.x = block_size

extern "C" __global__ void kernel_entry(float* A, int lda, float* B, int ldb, int N, int M, int num_batches) {
    const int batch_id = blockIdx.z;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < M; ++k) {
        const int idx_A = row * lda + k;
        sum += A[idx_A] * A[idx_A];
    }

    // Removed the syncthreads() here
    if (col == row) {
        B[row * ldb + col] = sum;
    }
}
