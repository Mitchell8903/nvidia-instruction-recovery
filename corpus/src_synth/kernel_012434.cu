// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is CSR, numerical phase)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_data, const int* A_indices, const int* A_offsets,
    const float* B_data, const int* B_indices, const int* B_offsets,
    float* C_data, int* C_indices, int* C_offsets,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = A_offsets[row]; k < A_offsets[row + 1]; ++k) {
        int A_col = A_indices[k];
        if (A_col >= N) break; // Bounds check
        float A_val = A_data[k];

        for (int kk = B_offsets[A_col]; kk < B_offsets[A_col + 1]; ++kk) {
            int B_col = B_indices[kk];
            if (B_col == col) {
                sum += A_val * B_data[kk];
                break;
            }
        }

        // Removed __syncthreads() to introduce WAR race
    }

    C_data[row * N + col] = sum; // Write phase
}
