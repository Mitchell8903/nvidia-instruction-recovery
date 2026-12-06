// task: Batched GEMM, C=A*B, int8 input, int32 accumulation, float32 output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int8_t clip(int32_t x) {
    return (x > 127) ? 127 : ((x < -128) ? -128 : x);
}

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, float* C, int M, int N, int K) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;

    if (m >= M || n >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += static_cast<float>(A[m * K + k]) * static_cast<float>(B[k * N + n]);
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
    C[m * N + n] = sum;
}
