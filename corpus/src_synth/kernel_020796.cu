// task: Quantized GEMM (int8 inputs, int32 accumulator, float output)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* A,
    const char* B,
    const short* C,
    float* D,
    int M,
    int N,
    int K,
    int lda,
    int ldb,
    int ldc) {

    // Define thread block and grid dimensions
    __shared__ char As[16][16];
    __shared__ char Bs[16][16];

    // Calculate row index for A, column index for B, and depth index for C
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.z;

    float sum = 0.0f;

    // Perform GEMM with quantized inputs
    if (row < M && col < N) {
        for (int kk = 0; kk < K; kk += 16) {
            // Load A and B into shared memory
            As[threadIdx.y][threadIdx.x] = A[row * lda + kk + threadIdx.x];
            Bs[threadIdx.y][threadIdx.x] = B[col + kk * ldb];

            // Compute the dot product
            for (int i = 0; i < 16; ++i) {
                sum += static_cast<int32_t>(As[i][threadIdx.x]) * static_cast<int32_t>(Bs[threadIdx.y][i]);
            }

            __syncthreads();
        }
    }

    // Store the result in D
    if (row < M && col < N) {
        D[row * ldc + col] = sum;
    }
}
