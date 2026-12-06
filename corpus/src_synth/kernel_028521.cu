// task: Tiled half-precision GEMM with shared memory and tensor cores
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix
// bounds: M, N, K are the dimensions of the matrices
// launch: (gridDim.x * blockDim.x) >= M, (gridDim.y * blockDim.y) >= N, (gridDim.z * blockDim.z) >= K
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    const int tileM = 16;
    const int tileN = 16;
    const int tileK = 8;

    __shared__ float As[tileM][tileK];
    __shared__ float Bs[tileK][tileN];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    float Cvalue = 0.0f;

    for (int k = 0; k < K / tileK; ++k) {
        // Load A and B into shared memory
        As[ty][tx] = A[M * (by * tileM + ty) + bx * tileK + tx];
        Bs[tx][ty] = B[K * (tx * tileN + ty) + k * tileK + bx];

        __syncthreads();

        // Perform the computation
        for (int m = 0; m < tileK; ++m) {
            Cvalue += As[ty][m] * Bs[m][ty];
        }

        // Removed __syncthreads(); to introduce RAW race
    }

    // Store the result in C
    int cRow = by * tileM + ty;
    int cCol = bx * tileN + tx;

    if (cRow < M && cCol < N) {
        C[cRow * N + cCol] = Cvalue;
    }
}
