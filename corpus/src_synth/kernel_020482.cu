// task: Update cluster amplitudes using a direct inversion in iterative subspace (DIIS) approach, float.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void update_amplitudes(float* A, float* B, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int row = idx / n;
    int col = idx % n;

    __shared__ float shared_A[16][16];
    __shared__ float shared_B[16][16];

    int tx = threadIdx.x % 16;
    int ty = threadIdx.y % 16;

    if (row < n && col < n) {
        shared_A[ty][tx] = A[row * n + col];
        shared_B[ty][tx] = B[row * n + col];
    }

    // Injected barrier divergence
    if (threadIdx.x < 8) {
        __syncthreads();
    }

    float update_value = 0.0f;
    for (int k = 0; k < min(16, n); ++k) {
        update_value += shared_A[k][tx] * shared_B[ty][k];
    }

    if (row < n && col < n) {
        B[row * n + col] += update_value;
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, int n) {
    update_amplitudes(A, B, n);
}
