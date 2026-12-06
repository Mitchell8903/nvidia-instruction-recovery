// task: Optimize multi-stage production with TF32 (TF32, cost propagation, sum product).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: input matrix (float), B: input vector (float), C: output vector (float)
// bounds: A is MxN, B is Nx1, C is Mx1
// launch: gridDim.x = ceil(M / blockDim.x), blockDim.x <= M, gridDim.y = 1, blockDim.y = 1

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N) {
    __shared__ float s_A[256];
    __shared__ float s_B[256];

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int i = 0; i < N; i += 256) {
        int idx_A = row * N + i;
        int idx_B = i;
        if (i < N) s_A[threadIdx.x] = A[idx_A];
        if (i < N) s_B[threadIdx.x] = B[idx_B];
        __syncthreads();

        for (int j = 0; j < 256; ++j) {
            if (i + j < N) sum += s_A[j] * s_B[j];
        }
        __syncthreads();
    }

    C[row] = sum;
}
