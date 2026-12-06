// task: Matrix-matrix product (C=A*B) float, A with leading dimension stride
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix A of size m x k, stride lda for rows
//         B - input matrix B of size k x n
//         C - output matrix C of size m x n
// bounds: m > 0, k > 0, n > 0, lda >= m
// launch: (m/k+1) x (n/64+1) threads per block, with shared memory of size 256x32 floats

__device__ float dotprod(const float* A, const float* B, int k) {
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        sum += A[j] * B[j];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int m, int k, int n, int lda) {
    __shared__ float sA[256], sB[32];

    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * 64 + threadIdx.x;

    if (row < m && col < n) {
        float Cval = 0.0f;
        for (int i = 0; i < k; i += blockDim.x) {
            sA[threadIdx.x] = A[row * lda + i + threadIdx.x];
            __syncthreads(); // Removed from here

            sB[threadIdx.x % 32] = B[(i + threadIdx.x / 32) * n + col];
            __syncthreads();

            int j;
            for (j = 0; j < blockDim.x; j += 32) {
                if (threadIdx.x < 32 && i + j < k) {
                    Cval += sA[j] * sB[threadIdx.x % 32];
                }
            }
        }

        C[row * n + col] = Cval;
    }
}
