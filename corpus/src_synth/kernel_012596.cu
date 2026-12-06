// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is COO, with bitmask for row participation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define INVALID_COO_INDEX (-1)
#define ROW_PARTICIPATION_MASK ((long long)1 << 63)

__device__ float safeMultiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(
    const int* A_rowPtr,
    const int* A_colInd,
    const float* A_vals,
    const int* B_rowPtr,
    const int* B_colInd,
    const float* B_vals,
    int M, int N, int K,
    int* C_rowIdx,
    int* C_colInd,
    float* C_vals,
    long long* rowParticipationMask
) {
    long long threadId = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadId >= M * K) return;

    int row = threadId / K;
    int col = threadId % K;

    float sum = 0.0f;
    for (int k = A_rowPtr[row]; k < A_rowPtr[row + 1]; ++k) {
        int a_col = A_colInd[k];
        if (a_col >= N || a_col >= col) break;
        for (int b_k = B_rowPtr[a_col]; b_k < B_rowPtr[a_col + 1]; ++b_k) {
            if (B_colInd[b_k] == col) {
                sum += safeMultiply(A_vals[k], B_vals[b_k]);
                break; // Only one element per column in B
            }
        }
    }

    int C_index = atomicAdd((int*)&C_rowIdx[row * K + col], 1);
    if (C_index < M * N) {
        C_rowIdx[row * K + col] = C_index;
        C_colInd[C_index] = col;
        C_vals[C_index] = sum;
    }

    // Update row participation mask
    long long* maskPtr = &rowParticipationMask[row];
    if (sum != 0.0f) {
        atomicOr(maskPtr, ROW_PARTICIPATION_MASK);
    }

    // Inject barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
