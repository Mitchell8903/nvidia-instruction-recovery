// task: GEMM (float) with specialized large tile sizes (e.g., 64x64)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - matrix a, B - matrix b, C - output matrix, M - rows of A and C, N - columns of B and C, K - common dimension
// bounds: A[M][K], B[K][N], C[M][N]
// launch: gridDim.x = (M + 63) / 64, blockDim.x = 64; gridDim.y = (N + 63) / 64, blockDim.y = 64
extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int M, int N, int K) {
    __shared__ float As[64][65];
    __shared__ float Bs[64][65];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Csub = 0.0f;

    for (int k = 0; k < K; k += 64) {
        if (row < M && k + threadIdx.x < K) As[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        else As[threadIdx.y][threadIdx.x] = 0.0f;
        
        if (col < N && k + threadIdx.x < K) Bs[threadIdx.y][threadIdx.x] = B[(k + threadIdx.x) * N + col];
        else Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int kk = 0; kk < 64; ++kk) Csub += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N) C[row * N + col] = Csub;
}
