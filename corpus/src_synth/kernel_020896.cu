// task: Matrix addition with broadcast (scalar-matrix)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, B - scalar value to add, C - output matrix
// bounds: A and C must have the same dimensions [M][N], B is a scalar
// launch: gridDim.x = (M+255)/256, blockDim.x = 256; gridDim.y = (N+255)/256, blockDim.y = 256

__device__ float broadcast_add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A, const float B, float* C, int M, int N) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < M && col <= N) {  // Injected out-of-bounds READ vulnerability
        C[row * N + col] = broadcast_add(A[row * N + col], B);
    }
}
