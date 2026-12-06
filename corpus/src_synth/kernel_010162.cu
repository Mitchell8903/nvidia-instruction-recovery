// task: Transpose a small matrix (float) in shared memory, for use in multi-asset simulation.
// injection_type: divergent_thread

// args:   A: input float matrix, N: dimension of the matrix
// bounds: N is at least 1 and not greater than 32
// launch: 1 block with N threads

#include <cuda_runtime.h>

__device__ void transpose(float* A, float* B, int N) {
    __shared__ float s_A[32][32];

    // Load data into shared memory
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < N && col < N) {
        s_A[threadIdx.y][threadIdx.x] = A[row * N + col];
    }
    __syncthreads();

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Transpose data from shared memory to global memory
    if (threadIdx.x < N && threadIdx.y < N) {
        B[col * N + row] = s_A[threadIdx.y][threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    transpose(A, B, N);
}
