// task: Matrix-matrix multiply (C=A*B) float, using __ldg for A and shared memory for B
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define TILE_WIDTH 16

__device__ float ldg_float(const float* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int M, int N, int K) {
    __shared__ float sB[TILE_WIDTH][TILE_WIDTH];

    int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

    float Csub = 0.0f;

    for (int k = 0; k < K; k += TILE_WIDTH) {
        sB[threadIdx.y][threadIdx.x] = ldg_float(B + row * N + k + threadIdx.x);

        __syncthreads();

        if (threadIdx.x == 0) { // Introduce barrier divergence
            __syncthreads();
        }

        for (int m = 0; m < TILE_WIDTH; ++m) {
            Csub += A[row * K + k + m] * sB[m][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = Csub;
    }
}
