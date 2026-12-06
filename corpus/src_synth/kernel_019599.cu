// task: Compute Schur complement S = C - B * inv(D) * Bt (float, block-sparse).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float matmulShared(const float* A, const float* B, int m, int n, int k) {
    __shared__ float As[32][32];
    __shared__ float Bs[32][32];

    int row = threadIdx.y;
    int col = threadIdx.x;

    float sum = 0.0f;
    for (int i = 0; i < k; i += 32) {
        As[row][col] = A[row * n + i + col];
        Bs[row][col] = B[i * n + row + col];

        for (int j = 0; j < 32; ++j) {
            sum += As[row][j] * Bs[j][col];
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(const float* C, const float* B, const float* D, float* S, int m, int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < m * n) {
        int row = idx / n;
        int col = idx % n;

        // Compute S[row][col] = C[row][col] - B[row][:] * inv(D) * B[col][:]
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += matmulShared(B + row * n, D + i * k, n, 1, k);
        }

        S[row * n + col] = C[row * n + col] - sum;
    }
}
