// task: Matrix-matrix multiply (C=A*B) for two tridiagonal matrices float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix A, B - input matrix B, C - output matrix C
// bounds: A and B are square matrices of size N x N
// launch: (N + 127) / 128 per block; gridDim.x * blockDim.x >= N

__device__ float tridiagonal_multiply(float a, float b, float c, float x, float y, float z) {
    return a * x + b * y + c * z;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        for (int k = 0; k < N; ++k) {
            long long a_idx = (long long)idx * N + k;
            long long b_idx = (long long)k * N + idx;

            float x = A[a_idx];
            float y = B[b_idx];

            if (idx > 0 && k < N - 1) {
                float z = A[a_idx - N + 1];
                C[idx * N + k] = tridiagonal_multiply(0.0f, 1.0f, 0.0f, x, y, z);
            } else if (idx > 0 && k == N - 1) {
                float z = A[a_idx - N + 1];
                C[idx * N + k] = tridiagonal_multiply(0.0f, 1.0f, 0.0f, x, y, 0.0f);
            } else if (idx == 0 && k < N - 1) {
                float z = A[a_idx + 1];
                C[idx * N + k] = tridiagonal_multiply(0.0f, 1.0f, 0.0f, x, y, z);
            } else if (idx == 0 && k == N - 1) {
                float z = A[a_idx + 1];
                C[idx * N + k] = tridiagonal_multiply(0.0f, 1.0f, 0.0f, x, y, 0.0f);
            }
        }
    }
}
