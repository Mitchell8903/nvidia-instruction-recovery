// task: Batched matrix multiply (C=A*B) for half, with B^T in shared memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - pointer to input matrix A, B - pointer to input matrix B^T, C - pointer to output matrix C
// bounds: A is m x k, B is n x k (B^T is k x n), C is m x n
// launch: gridDim.x = (m + 31) / 32, blockDim.x = 32

extern "C" __global__ void kernel_entry(float* A, float* B_T, float* C, int m, int n, int k) {
    __shared__ float shared_B[32][32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;

    if (row < m && col < n) {
        for (int i = 0; i < k; i += 32) {
            __syncthreads();
            if (i + threadIdx.x < k) {
                shared_B[threadIdx.y][threadIdx.x] = B_T[i * n + row];
            }
            __syncthreads();

            for (int j = 0; j < 32; ++j) {
                sum += A[row * k + i + j] * shared_B[j][col];
            }
        }
    }

    C[row * n + col] = sum;
}
