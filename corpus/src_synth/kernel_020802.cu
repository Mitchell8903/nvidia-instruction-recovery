// task: Batched GEMM (int8 input, int8 output) using Tensor Cores
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* A,
    const char* B,
    char* C,
    int M,
    int N,
    int K,
    int lda,
    int ldb,
    int ldc)
{
    __shared__ int32_t As[16][16];
    __shared__ int32_t Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int32_t sum = 0;

    for (int k = 0; k < K; k += 16) {
        if (row < M && k + threadIdx.x <= K) { // Out-of-bounds READ: change "<" to "<="
            As[threadIdx.y][threadIdx.x] = static_cast<int32_t>(A[row * lda + k + threadIdx.x]);
        } else {
            As[threadIdx.y][threadIdx.x] = 0;
        }
        __syncthreads();

        if (col < N && k + threadIdx.y <= K) { // Out-of-bounds READ: change "<" to "<="
            Bs[threadIdx.x][threadIdx.y] = static_cast<int32_t>(B[(k + threadIdx.y) * ldb + col]);
        } else {
            Bs[threadIdx.x][threadIdx.y] = 0;
        }
        __syncthreads();

        for (int m = 0; m < 16; ++m) {
            sum += As[threadIdx.y][m] * Bs[m][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * ldc + col] = static_cast<char>(sum);
    }
}
