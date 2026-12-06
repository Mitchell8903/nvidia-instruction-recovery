// task: Sparse triangular solve (forward) for CSR matrix, fine-grained wave-front (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_colIdx, const int* A_rowPtr, const float* B, float* X, int N) {
    // args:   A_val - values of the CSR matrix, A_colIdx - column indices, A_rowPtr - row pointers, B - right-hand side vector, X - solution vector, N - number of rows/columns
    // bounds: N > 0, A_rowPtr has length N+1, A_colIdx has length equal to A_rowPtr[N], B and X have length N
    // launch: gridDim.x * blockDim.x >= N

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        float sum = 0.0f;
        for (int i = A_rowPtr[tid]; i < A_rowPtr[tid + 1]; ++i) {
            if (A_colIdx[i] > tid) break; // Only consider lower triangular part
            sum += A_val[i] * X[A_colIdx[i]];
        }
        // Injected WAW data race: non-atomic write instead of atomicAdd
        X[tid] = B[tid] - sum;
    }
}
