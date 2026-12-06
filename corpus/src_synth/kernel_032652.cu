// task: Tensor core acceleration for int8 matrix multiplication
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define TILE_WIDTH 16

__device__ __forceinline__ int8_t saturate_cast(int val) {
    return (val > 127) ? 127 : ((val < -128) ? -128 : val);
}

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, int32_t* C, int rows, int cols, int K) {
    __shared__ int32_t As[TILE_WIDTH][TILE_WIDTH];
    __shared__ int32_t Bs[TILE_WIDTH][TILE_WIDTH];

    int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int col = blockIdx.x * TILE_WIDTH + threadIdx.x;
    int32_t sum = 0;

    for (int k = 0; k < K / 4; ++k) {
        As[threadIdx.y][threadIdx.x] = A[row * K + k * 4 + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(k * 4 + threadIdx.y) * cols + col];

        if (threadIdx.x < TILE_WIDTH) { __syncthreads(); } // Divergent barrier

        for (int m = 0; m < TILE_WIDTH; ++m) {
            sum += As[m][threadIdx.x] * Bs[threadIdx.y][m];
        }

        __syncthreads();
    }

    if (row < rows && col < cols) {
        C[row * cols + col] = saturate_cast(sum);
    }
}
