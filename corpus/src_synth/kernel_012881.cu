// task: Batched Matrix general multiplication (C_b=A_b*B_b) for float using shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_b - input matrix A of size m x k, B_b - input matrix B of size k x n, C_b - output matrix C of size m x n
// bounds: m >= 1, k >= 1, n >= 1
// launch: threads per block (m/n, k/n)

__device__ float dotProduct(const float* A, const float* B, int aRowPitch, int bColPitch, int k) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += A[i * aRowPitch] * B[i * bColPitch];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int m, int n, int k) {
    extern __shared__ float s_A[];
    extern __shared__ float s_B[];

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        s_A[threadIdx.y * blockDim.x + threadIdx.x] = A[row * k + col];
        s_B[threadIdx.y * blockDim.x + threadIdx.x] = B[col * n + row];

        __syncthreads();

        float acc = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            acc += s_A[i * blockDim.y + threadIdx.y] * s_B[i * blockDim.y + threadIdx.y];
        }

        C[row * n + col] = acc;
    }
}
