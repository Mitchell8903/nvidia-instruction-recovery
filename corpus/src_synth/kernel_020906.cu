// task: Fused GEMM + LayerNorm (forward pass)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A (input matrix), B (input matrix), C (output matrix), gamma (LayerNorm scale), beta (LayerNorm bias), mean (LayerNorm mean), var (LayerNorm variance)
// bounds: A and B are of size MxK, C is of size MxN, gamma and beta are of size N
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y == K, gridDim.z * blockDim.z == N

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, const float* gamma, const float* beta, const float* mean, const float* var) {
    int M = blockIdx.x * blockDim.x + threadIdx.x;
    int K = blockIdx.y * blockDim.y + threadIdx.y;
    int N = blockIdx.z * blockDim.z + threadIdx.z;

    if (M >= gridDim.x * blockDim.x || K >= gridDim.y * blockDim.y || N >= gridDim.z * blockDim.z) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[M * K + k] * B[k * N + N];
    }
    C[M * N + N] = sum;

    if (M == blockIdx.x * blockDim.x && K == blockIdx.y * blockDim.y && N == blockIdx.z * blockDim.z) {
        float normalized_value = (C[M * N + N] - mean[N]) / sqrt(var[N]);
        C[M * N + N] = gamma[N] * normalized_value + beta[N];
    }

    __syncthreads(); // Remove this barrier
}
