// task: Matrix-matrix multiply (C=A*B) with shared memory banking awareness float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix A in global memory, B: input matrix B in global memory, C: output matrix C in global memory
// bounds: A and B are of size MxK and KxN respectively, where M, K, N are positive integers
// launch: Grid dimension (M/16, N/16), Block dimension (16, 16)
extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int M, int K, int N) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int Row = by * 16 + ty;
    int Col = bx * 16 + tx;

    float Cvalue = 0.0f;

    __syncthreads();

    for (int m = 0; m < K / 16; ++m) {
        if (Row < M && m * 16 + tx < K) {
            As[ty][tx] = A[Row * K + m * 16 + tx];
        } else {
            As[ty][tx] = 0.0f;
        }

        if (Col < N && m * 16 + ty < K) {
            Bs[ty][tx] = B[(m * 16 + ty) * N + Col];
        } else {
            Bs[ty][tx] = 0.0f;
        }

        __syncthreads();

        for (int k = 0; k < 16; ++k) {
            Cvalue += As[ty][k] * Bs[k][tx];
        }

        // Injected WAW race: remove the if condition
        // C[Row * N + Col] = Cvalue;
    }

    __syncthreads();

    if (Row < M && Col < N) {
        C[Row * N + Col] = Cvalue; // Original write operation
    }
}
