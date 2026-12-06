// task: Matrix transposition (A_ij -> A_ji) in-place for square matrices, shared memory, float.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void transpose(float* A, float* B, int n) {
    __shared__ float s_A[32][32];

    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        s_A[threadIdx.y][threadIdx.x] = A[row * n + col];
        __syncthreads();

        // Introduce out-of-bounds read
        B[col * n + row] = s_A[threadIdx.x][threadIdx.y + 1];  // Shifted by +1
    }
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int n) {
    transpose(src, dst, n);
}
