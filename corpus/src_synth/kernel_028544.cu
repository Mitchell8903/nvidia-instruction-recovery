// task: Fused computation of Q*K^T and Softmax for float attention scores
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix Q, B - input matrix K^T, C - output matrix S
// bounds: A is MxK, B is KxN, C is MxN
// launch: gridDim.x = (M + 31) / 32, blockDim.x = 32

__device__ float softmax(float x) {
    const float max_exp = 89.0f; // Upper limit for exp to avoid overflow
    return __expf(x - max_exp);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int K, int N) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    // Remove the if guard to allow multiple threads to write to the same address
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[m * K + k] * B[k * N + threadIdx.x];
    }
    C[m * N + threadIdx.x] = softmax(sum); // Plain non-atomic write instead of atomicAdd
}
