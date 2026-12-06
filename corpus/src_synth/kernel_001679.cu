// task: Matrix multiply (C=A*B) for int8, result in int32, with explicit L2 hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A pointer to input matrix A, B pointer to input matrix B, C pointer to output matrix C
// bounds: A and B are MxN and NxK matrices respectively, C is MxK
// launch: Grid size (M+31)/32 x (K+31)/32, Block size 32x32

__device__ int8_t mul(int8_t a, int8_t b) {
    return static_cast<int>(a) * static_cast<int>(b);
}

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, int32_t* C, long long M, long long N, long long K) {
    __shared__ int32_t As[32][32];
    __shared__ int32_t Bs[32][32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int32_t Cvalue = 0;

    for (long long k = 0; k < N; k += blockDim.x) {
        As[threadIdx.y][threadIdx.x] = A[row * N + k + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(k + threadIdx.x) * K + col];

        // Removed __syncthreads() here

        for (int m = 0; m < blockDim.x; ++m) {
            Cvalue += As[threadIdx.y][m] * Bs[m][threadIdx.x];
        }

        __syncthreads(); // Added back here
    }

    if (row < M && col < K) {
        C[row * K + col] = static_cast<int8_t>(Cvalue);
    }
}
