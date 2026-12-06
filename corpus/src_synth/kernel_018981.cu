// task: Sparse LK: solve 2x2 system for flow update at a feature point (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - 4x4 matrix, b - right-hand side vector, x - output solution vector, n - size of the system
// bounds: n must be even and at least 2
// launch: one block per row of A (n/2 blocks)
extern "C" __global__ void kernel_entry(float* A, float* b, float* x, int n) {
    __shared__ float sharedA[4];
    __shared__ float sharedB[2];

    int idx = blockIdx.x * 2 + threadIdx.x;
    if (idx < n && idx + 1 < n) {
        // Load A and b into shared memory
        sharedA[threadIdx.x] = A[idx * n + idx];
        sharedA[threadIdx.x + 2] = A[idx * n + idx + 1];
        sharedB[threadIdx.x] = b[idx];
        __syncthreads();

        // Solve the 2x2 system using LU decomposition
        float D = sharedA[0] * sharedA[3] - sharedA[1] * sharedA[2];
        if (D == 0.0f) {
            x[idx] = 0.0f;
            x[idx + 1] = 0.0f;
        } else {
            float invD = 1.0f / D;
            x[idx] = (sharedA[3] * sharedB[threadIdx.x] - sharedA[1] * sharedB[threadIdx.x + 1]) * invD;
            x[idx + 1] = (-sharedA[2] * sharedB[threadIdx.x] + sharedA[0] * sharedB[threadIdx.x + 1]) * invD;
        }
    }

    if (threadIdx.x < 2) { __syncthreads(); } // Introduce barrier divergence
}
