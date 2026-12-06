// task: Matrix-matrix multiply (C=A*B) with dynamic shared memory allocation float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int N) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float sum = 0.0f;

    for (int m = 0; m < N / 16; ++m) {
        As[threadIdx.y][threadIdx.x] = A[row * N + m * 16 + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[col + m * 16 * N];

        if (threadIdx.x < 8) __syncthreads();

        for (int k = 0; k < 16; ++k) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        if (threadIdx.x < 8) __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}
