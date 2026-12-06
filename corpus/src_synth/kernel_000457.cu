// task: Matrix-matrix multiply (C=A*B) using cooperative launch float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int widthA, int heightA, int widthB) {
    __shared__ float sA[32][32];
    __shared__ float sB[32][32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cval = 0.0f;

    for (int m = 0; m < ((widthA - 1) / 32 + 1); ++m) {
        if (row < heightA && m * 32 + threadIdx.x < widthA) {
            sA[threadIdx.y][threadIdx.x] = A[row * widthA + m * 32 + threadIdx.x];
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < widthB && m * 32 + threadIdx.y < heightA) {
            sB[threadIdx.y][threadIdx.x] = B[(m * 32 + threadIdx.y) * widthB + col];
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (threadIdx.x == 0) __syncthreads(); // Injected barrier divergence

        for (int k = 0; k < blockDim.x; ++k) {
            Cval += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        }

        if (threadIdx.x == 0) __syncthreads(); // Injected barrier divergence
    }

    if (row < heightA && col < widthB) {
        C[row * widthB + col] = Cval;
    }
}
