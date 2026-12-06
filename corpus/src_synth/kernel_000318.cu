// task: GEMM (float) C=A*B, using __ldg for A and B
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float ldg(const float* addr) {
    return __ldg(addr);
}

extern "C" __global__ void kernel_entry(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = ldg(&A[idx / N * K + k]);
        float b = ldg(&B[k * N + idx % N]);
        sum += a * b;

        __syncthreads(); // Move this barrier to before the write
    }

    C[idx] = sum;
}
