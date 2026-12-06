// task: Batched GEMM, C=A*B, float32, using custom warp-level GEMM.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix A (float*), B - input matrix B (float*), C - output matrix C (float*),
//         M - number of rows in A and C, N - number of columns in B and C, K - number of columns in A and rows in B
// bounds: M > 0, N > 0, K > 0, lda >= M, ldb >= K, ldc >= M
// launch: 1 block per row of C, blockDim.x = warp size (32)
extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K, int lda, int ldb, int ldc) {
    __shared__ float As[16][16], Bs[16][16];
    
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    int k;

    float Cvalue = 0.0f;
    
    if (row < M && col < N) {
        for (k = 0; k <= K; k += 16) { // Change 'k < K' to 'k <= K'
            As[threadIdx.y][threadIdx.x] = A[row * lda + k + threadIdx.x]; // No change
            Bs[threadIdx.y][threadIdx.x] = B[(k + threadIdx.x) * ldb + col + 1]; // Shift index by +1

            __syncthreads();

            for (int j = 0; j < 16; ++j) {
                Cvalue += As[threadIdx.y][j] * Bs[j][threadIdx.x];
            }

            __syncthreads();
        }
        
        C[row * ldc + col] = Cvalue;
    }
}
