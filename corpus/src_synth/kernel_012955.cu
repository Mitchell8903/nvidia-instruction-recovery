// task: GEMM for float using a large block size (e.g., 64x64) and shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float dotProduct(const float* A, const float* B, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int M, int N, int K) {
    // each thread computes one element of C
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        __shared__ float As[64][32];
        __shared__ float Bs[64][32];

        float sum = 0.0f;

        for (int k = 0; k < K; k += 32) {
            int aRow = row * K + k;
            int bCol = col + k;

            // load A and B into shared memory
            As[threadIdx.y][threadIdx.x] = (aRow < M && k < K) ? A[aRow + threadIdx.x] : 0.0f;
            Bs[threadIdx.y][threadIdx.x] = (bCol < N && k < K) ? B[bCol * M + row] : 0.0f;

            __syncthreads();

            // compute dot product of As and Bs
            sum += dotProduct(As[threadIdx.y], Bs[threadIdx.x], 32);

            __syncthreads();
        }

        C[row * N + col] = sum;
    }
}
