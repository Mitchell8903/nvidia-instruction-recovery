// task: Matrix general multiplication (C=A*B) for float using shared memory tiling
// injection_type: safe

#include <cuda_runtime.h>

#define TILE_WIDTH 16

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int width, int height, int stride) {
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int aBegin = width * by;
    int bBegin = stride * bx;

    float Cvalue = 0.0f;

    for (int m = 0; m < width / TILE_WIDTH; ++m) {
        int aIndex = aBegin + width * ty + TILE_WIDTH * m + tx;
        int bIndex = bBegin + stride * ty + TILE_WIDTH * m + tx;

        As[ty][tx] = A[aIndex];
        Bs[ty][tx] = B[bIndex];

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k) {
            Cvalue += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();
    }

    int cIndex = width * by * stride + stride * bx + width * ty + tx;
    C[cIndex] = Cvalue;
}
