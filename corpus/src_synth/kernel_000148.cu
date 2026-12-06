// task: Batched matrix-vector multiply (Y_b=A_b*X_b) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to batch of matrices (float), B - pointer to batch of vectors (float), C - pointer to output batch of vectors (float)
// bounds: A is NxN, X and Y are N elements per batch, batch size is M
// launch: M blocks, each with N threads

extern "C" __global__ void kernel_entry(float* A, float* X, float* Y, int N, int M) {
    const int b = blockIdx.x;
    const int n = threadIdx.x;

    if (n < N) {
        for (int i = 0; i < N; ++i) {
            // Injected WAW data race by replacing atomicAdd with a plain non-atomic write
            Y[b * N + n] += A[b * N * N + n * N + i] * X[b * N + i];
        }
    }
}
