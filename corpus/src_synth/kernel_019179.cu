// task: Compute inverse square root for matrix determinant (float, __frsqrt_rn)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix, n - size of the matrix
// bounds: A must be a valid float pointer to an n x n matrix, n > 0
// launch: (n+31)/32, (n+31)/32, 1

__device__ float inv_sqrt(float x) {
    return __frsqrt_rn(x);
}

extern "C" __global__ void kernel_entry(float* A, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n) return;

    float determinant = 0.0f;
    if (row == col) {
        determinant = A[row * n + col];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    if (row < n && col < n) {
        A[row * n + col] = inv_sqrt(A[row * n + col]);
    }
}
