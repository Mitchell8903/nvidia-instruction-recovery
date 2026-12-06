// task: Convert dense matrix to sparse CSR format (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, int* rowPtr, float* values, int* cols, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;

    for (int j = 0; j < N; ++j) {
        int idx = i * N + j;
        if (A[idx] != 0.0f) {
            rowPtr[i]++;
        }
    }

    __syncthreads();

    // Compute prefix sum
    if (i > 0) {
        rowPtr[i] += rowPtr[i - 1];
    }

    __syncthreads();

    for (int j = 0; j < N; ++j) {
        int idx = i * N + j;
        if (A[idx] != 0.0f) {
            values[rowPtr[i] - 1] = A[idx];
            cols[rowPtr[i] - 1] = j;
            rowPtr[i]--;
        }
    }
}
