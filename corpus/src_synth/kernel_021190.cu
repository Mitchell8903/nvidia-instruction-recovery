// task: Perform a batched sparse-dense matrix multiplication for environment interaction (float, int8)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - float* to dense matrix in row-major order, B - int8_t* to sparse matrix values, C - float* to output matrix, ia - int32_t* to row pointers of sparse matrix, ja - int32_t* to column indices of sparse matrix
// bounds: A is MxK, B is NxK with N <= M, ia and ja are N+1 and K elements respectively, C is MxN
// launch: (M + 255) / 256 x K

extern "C" __global__ void kernel_entry(float* A, int8_t* B, float* C, int32_t* ia, int32_t* ja, int M, int N, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    for (int k = 0; k < K; ++k) {
        float acc = 0.0f;
        for (int n = ia[k]; n < ia[k+1]; ++n) {
            int col = ja[n];
            if (col >= N) continue;
            acc += A[row * K + k] * static_cast<float>(B[n]);
        }
        __syncthreads();
        C[row * N + k] = acc;
    }
}
