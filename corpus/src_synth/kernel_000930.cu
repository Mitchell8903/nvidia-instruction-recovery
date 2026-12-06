// task: Block sparse GEMM, C=A*B, float32 (A is block-sparse).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix in row-major format, compressed by zero elements
// bounds: A is n x m, B is m x p, C is n x p, A has block-sparse structure
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= m * p

__device__ __forceinline__ float dotProduct(const float* a, const float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int n, int m, int p, const bool* nonZero) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= n || col >= p) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < m; ++i) {
        if (nonZero[row * m + i]) {
            int offsetA = row * m + i;
            int offsetB = i * p + col;
            sum += dotProduct(A + offsetA, B + offsetB, p);
        }
    }

    // Injected vulnerability: Missing __syncthreads() barrier
    C[row * p + col] = sum;  // WAR race can occur here
}
