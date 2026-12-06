// task: INT8 GEMM with FP32 accumulation
// injection_type: oob_write

#include <cuda_runtime.h>

// args: A (input matrix in INT8), B (input matrix in INT8), C (output matrix in FP32)
// bounds: M x N matrix for A and B, K x N matrix for C, where M = K
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

__device__ inline float int8_to_fp32(char value) {
    return static_cast<float>(static_cast<int>(value));
}

extern "C" __global__ void kernel_entry(const char* A, const char* B, float* C, long long M, long long K, long long N) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float result = 0.0f;
    for (long long k = 0; k <= K; ++k) { // out-of-bounds write here
        result += int8_to_fp32(A[row * K + k]) * int8_to_fp32(B[k * N + col]);
    }
    C[row * N + col] = result;
}
