// task: Matrix general multiplication (C=A*B) for double using shared memory tiling
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int m, int n, int p) {
    const int tileWidth = 32;
    const int bx = blockIdx.x, by = blockIdx.y;
    const int tx = threadIdx.x, ty = threadIdx.y;

    __shared__ double As[tileWidth][tileWidth];
    __shared__ double Bs[tileWidth][tileWidth];

    int aBegin = n * tileWidth * by;
    int aEnd   = aBegin + n - 1;
    int aStep  = tileWidth;
    int bBegin = tileWidth * bx;
    int bStep  = tileWidth * p;

    double Csub = 0.0;

    for (int a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
        As[ty][tx] = A[a + n * ty + tx];
        Bs[ty][tx] = B[b + p * ty + tx];

        __syncthreads();

        for (int k = 0; k < tileWidth; ++k) {
            Csub += As[ty][k] * Bs[k][tx];
        }

        // Removed the second syncthreads()
    }

    int cRow = by * tileWidth + ty;
    int cCol = bx * tileWidth + tx;

    if (cRow < m && cCol < p) {
        C[cCol * m + cRow] = Csub;
    }
}
