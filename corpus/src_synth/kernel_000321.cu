// task: GEMM (float) C=A*B, B with non-unit leading dimension
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K, int ldb) {
    // bounds: M > 0, N > 0, K > 0, ldb >= K
    // launch: (M+31)/32 * (N+31)/32

    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m < M && n < N) {
        float sum = 0.0f;
        for (int k = 0; k <= K; ++k) { // Change here to introduce OOB write
            sum += A[m * K + k] * B[k * ldb + n];
        }
        C[m * N + n] = sum;
    }
}
