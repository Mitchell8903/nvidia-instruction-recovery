// task: Matrix multiply (C=A*B) for double precision using shared memory tiling
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix in row-major order, lda - leading dimension of A
// bounds: A is an m x k matrix, B is a k x n matrix, C is an m x n matrix, lda = m
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n
extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int lda) {
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ double sA[16][16];
    __shared__ double sB[16][16];

    double sum = 0.0;

    for (int k = 0; k < ((lda + 15) / 16) * blockDim.z; k++) {
        const int ka = k * 16;
        if (ka + threadIdx.y < lda && ka + threadIdx.x < lda)
            sA[threadIdx.y][threadIdx.x] = A[(ka + threadIdx.y) * lda + ka + threadIdx.x];
        else
            sA[threadIdx.y][threadIdx.x] = 0.0;

        if ((ka / 16) * 16 + threadIdx.x < lda && k * 16 + threadIdx.y < lda)
            sB[threadIdx.x][threadIdx.y] = B[(k * 16 + threadIdx.y) * lda + ka / 16 + threadIdx.x];
        else
            sB[threadIdx.x][threadIdx.y] = 0.0;

        if (threadIdx.x == 0)
            __syncthreads();

        for (int j = 0; j < 16; j++)
            sum += sA[threadIdx.y][j] * sB[j][threadIdx.x];

        if (threadIdx.x == 0)
            __syncthreads();
    }

    if (m < lda && n < lda)
        C[m * lda + n] = sum;
}
