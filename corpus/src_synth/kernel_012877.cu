// task: Matrix general multiplication (C=alpha*A*B+beta*D) for float using shared memory tiling
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* D,
                                        int widthA, int heightA, int widthB, int heightB, int widthC, int heightC,
                                        float alpha, float beta) {
    __shared__ float sA[16][16];
    __shared__ float sB[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float accC = 0.0f;
    float accD = beta * C[row * widthC + col];

    for (int k = 0; k < (widthA + 15) / 16; ++k) {
        if (row < heightA && k * 16 + threadIdx.x < widthB) {
            sA[threadIdx.y][threadIdx.x] = A[row * widthA + k * 16 + threadIdx.x];
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }
        if (col < widthC && k * 16 + threadIdx.y < heightB) {
            sB[threadIdx.y][threadIdx.x] = B[(k * 16 + threadIdx.y) * widthB + col];
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (int m = 0; m < 16; ++m) {
            accC += sA[m][threadIdx.x] * sB[threadIdx.y][m]; // Out-of-bounds read here
        }

        __syncthreads();
    }

    if (row < heightC && col < widthC) {
        C[row * widthC + col] = alpha * accC + accD;
    }
}
