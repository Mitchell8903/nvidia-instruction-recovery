// task: GEMM (float) C=A*B, with block-level reduction for C updates
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to float matrix A in global memory
//         B - pointer to float matrix B in global memory
//         C - pointer to float matrix C in global memory
//         M - number of rows in A and C
//         N - number of columns in B and C
//         K - number of columns in A and rows in B
// bounds: 0 <= i < M, 0 <= j < N, 0 <= k < K
// launch: M blocks of N threads

__device__ float reduce(float x, float y) {
    return x + y;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float s_C[16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k += blockDim.z) {
            sum = reduce(sum, A[row * K + k] * B[k * N + col]);
        }
        s_C[threadIdx.y] = sum;

        __syncthreads();

        if (threadIdx.y == 0) {
            for (int i = 1; i <= blockDim.y; i++) { // Change to i <= blockDim.y
                s_C[0] = reduce(s_C[0], s_C[i]); // Change to s_C[i + 1]
            }
            atomicAdd(&C[row * N + col], s_C[0]);
        }
    }
}
