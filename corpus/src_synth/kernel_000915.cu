// task: Batched GEMM, C=A*B, float32, global memory direct.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A (input matrix), B (input matrix), C (output matrix)
// bounds: A is m x k, B is k x n, C is m x n
// launch: grid stride loop over all elements of C

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int k, int n) {
    __shared__ float As[32][32];
    __shared__ float Bs[32][32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int i = 0; i < k; i += blockDim.z) {
        int A_idx = row * k + i + threadIdx.z;
        int B_idx = i * n + col + threadIdx.z;

        if (row < m && i + threadIdx.z < k) As[threadIdx.y][threadIdx.x] = A[A_idx];
        else As[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads(); // Removed the sync here

        if (col < n && i + threadIdx.z < k) Bs[threadIdx.y][threadIdx.x] = B[B_idx];
        else Bs[threadIdx.y][threadIdx.x] = 0.0f;

        for (int j = 0; j < blockDim.x; ++j) {
            sum += As[threadIdx.y][j] * Bs[j][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) C[row * n + col] = sum;
}
