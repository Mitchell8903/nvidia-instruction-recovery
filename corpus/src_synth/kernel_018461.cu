// task: Batched Transposed GEMM (C=A*B^T, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (m x k), B - input matrix (k x n), C - output matrix (m x n)
// bounds: m > 0, k > 0, n > 0
// launch: blockIdx.x corresponds to row of C, blockIdx.y corresponds to column of C, blockDim.x = blockDim.y = 32
extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int k, int n) {
    __shared__ float shared_A[32][32];
    __shared__ float shared_B[32][32];

    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) {
        return;
    }

    float acc = 0.0f;

    for (int i = 0; i < k; i += blockDim.z) {
        shared_A[threadIdx.y][threadIdx.x] = A[row * k + i + threadIdx.z];
        shared_B[threadIdx.x][threadIdx.y] = B[(i + threadIdx.z) * n + col];

        __syncthreads();

        for (int j = 0; j < blockDim.z; ++j) {
            acc += shared_A[threadIdx.y][j] * shared_B[j][threadIdx.y];
        }

        // Injected WAW data race: non-atomic write to C[row * n + col]
        C[row * n + col] = acc;
    }
}
