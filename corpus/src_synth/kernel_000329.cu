// task: Batched GEMM (float) C_b=A_b*B_b, B_b_transposed
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_b - batch of matrices A in row-major order, dimensions MxK, float*
//         B_b_transposed - batch of transposed matrices B, dimensions NxK, float*
//         C_b - batch of output matrices C in row-major order, dimensions MxN, float*
// bounds: M > 0, K > 0, N > 0, A_b and B_b_transposed are properly aligned for shared memory
// launch: blocks per grid = (M+31)/32 * (N+31)/32, threads per block = 32x32

__device__ float dot_product(float* A, float* B, int M, int N) {
    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[k] * B[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A_b, float* B_b_transposed, float* C_b, int M, int K, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bid = blockIdx.y;

    if (tid < M && bid < N) {
        __shared__ float A_s[32];
        __shared__ float B_s[32];

        A_s[threadIdx.x] = A_b[tid + K * blockIdx.x];
        B_s[threadIdx.x] = B_b_transposed[bid + N * blockIdx.x];

        __syncthreads();

        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A_s[k] * B_s[k];
        }
        C_b[tid + bid * M] = sum;
    }
}
