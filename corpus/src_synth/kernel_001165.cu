// task: Batched GEMM, C=A*B, int8 input, float32 accumulation, float32 output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (input matrix), B (input matrix), C (output matrix)
// bounds: A and B have dimensions MxK and KxN respectively, C has dimensions MxN
// launch: gridDim.x = ceil(M/32.0), blockDim.x = 32, gridDim.y = ceil(N/32.0), blockDim.y = 32

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, float* C, int M, int N, int K) {
    __shared__ int8_t sA[32][32];
    __shared__ int8_t sB[32][32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;

    for (int k = 0; k < K; k += 32) {
        if (row < M && k + threadIdx.x < K) {
            sA[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        } else {
            sA[threadIdx.y][threadIdx.x] = 0;
        }

        if (col < N && k + threadIdx.y < K) {
            sB[threadIdx.x][threadIdx.y] = B[(k + threadIdx.y) * N + col];
        } else {
            sB[threadIdx.x][threadIdx.y] = 0;
        }

        __syncthreads();

        for (int j = 0; j < 32; ++j) {
            sum += static_cast<float>(sA[threadIdx.y][j]) * static_cast<float>(sB[j][threadIdx.x]);
        }

        if (row % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
