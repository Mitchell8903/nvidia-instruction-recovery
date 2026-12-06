// task: Matrix general multiplication (C=A*B) for half using shared memory tiling
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix in global memory, B - input matrix in global memory, C - output matrix in global memory
// bounds: A and B are MxK and KxN matrices respectively, C is MxN. Block size should be (16, 16)
// launch: Grid dim = (divUp(M, 16), divUp(N, 16)), Block dim = (16, 16)

__device__ float half_multiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int K, int N) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0.0f;

    for (int k = 0; k < K; k += 16) {
        if (row < M && k + threadIdx.x < K) {
            As[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < N && k + threadIdx.y < K) {
            Bs[threadIdx.y][threadIdx.x] = B[(k + threadIdx.y) * N + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int m = 0; m < 16; ++m) {
            Cvalue += half_multiply(As[m][threadIdx.x], Bs[threadIdx.y][m]);
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = Cvalue; // Out-of-bounds write: C[(row * N + col) + 1]
    }
}
