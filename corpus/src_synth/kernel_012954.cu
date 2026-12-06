// task: GEMM for float using a small block size (e.g., 8x8) and shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    __shared__ float As[8][9]; // 8x8 matrix for A with extra column for padding
    __shared__ float Bs[9][8]; // 8x8 matrix for B with extra row for padding

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;

    for (int k = 0; k < K; k += 8) {
        // Load A and B into shared memory
        As[threadIdx.y][threadIdx.x] = (row < M && k + threadIdx.x <= K) ? A[row * K + k + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (k + threadIdx.y < K && col < N) ? B[(k + threadIdx.y) * N + col] : 0.0f;

        __syncthreads();

        // Compute dot product
        sum += dotProduct(&As[threadIdx.y][0], &Bs[0][threadIdx.x], 8);

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
