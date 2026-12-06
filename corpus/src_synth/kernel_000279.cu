// task: Matrix element-wise modulo (C[i][j]=A[i][j]%M) int
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int M, int* C, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long idx = y * width + x;
        C[idx] = A[idx] % M;
        if (threadIdx.x < 128) { __syncthreads(); } // Injected barrier divergence
    }
}
