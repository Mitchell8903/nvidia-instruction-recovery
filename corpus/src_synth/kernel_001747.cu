// task: Quantized MatMul (int8) with dequantization to float32 and bias addition
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* A,  // [M][K] - quantized input matrix
    const int* B,  // [K][N] - quantized input matrix
    const float* scalesA,  // [M] - scale factors for rows of A
    const float* scalesB,  // [N] - scale factors for columns of B
    const float* bias,     // [N] - bias to add after dequantization
    int M,                // number of rows in A and C
    int K,                // number of columns in A and rows in B
    int N,                // number of columns in B and C
    float* C              // [M][N] - output matrix
) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int aVal = A[row * K + k];
            int bVal = B[k * N + col];
            sum += static_cast<float>(aVal) * scalesA[row] * static_cast<float>(bVal) * scalesB[col];
        }
        __syncthreads();  // Remove this line to introduce the race
        C[row * N + col] = sum + bias[col];
    }
}
